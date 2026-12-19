"""Zero-GPU CPU demonstration of UNCODE decoding debiasing.

Demonstrates both empirical biases identified in UNCODE (ACL 2026 Oral):
  1. Rigid Boundary Bias — U-shaped confidence inflation at left & right edges.
  2. Trivial Token Bias  — over-prioritizing high-frequency surface tokens.

Runs entirely on CPU in <2 seconds with zero model downloads, directly using
the bundled LLaDA & Dream reference corpora in ``data/baseline/``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from uncode import (
    generate,
    generate_with_entropy,
    generate_with_linear_position,
    generate_with_margin,
    generate_with_pc_sampler,
    get_default_baseline_path,
    load_baseline_prior,
    pc_sampler_function,
)


def _select_corpus_tokens(
    bg_freq: torch.Tensor,
    vocab_limit: int = 2048,
    n_trivial: int = 8,
    n_content: int = 24,
) -> Tuple[List[int], List[int]]:
    """Select real high-frequency trivial IDs and low-frequency content IDs below ``vocab_limit``."""
    sub = bg_freq[: vocab_limit - 1]  # reserve vocab_limit - 1 for [MASK]
    sorted_desc = torch.argsort(sub, descending=True).tolist()
    trivial_ids = [int(i) for i in sorted_desc[:n_trivial]]

    # Pick genuinely observed rare tokens (strictly above unseen Laplace floor, if available)
    floor_val = float(sub.min().item())
    observed_rare = [
        int(i)
        for i in reversed(sorted_desc)
        if float(sub[i].item()) > floor_val * 1.05 and int(i) not in trivial_ids
    ]
    if len(observed_rare) < n_content:
        observed_rare = [int(i) for i in reversed(sorted_desc) if int(i) not in trivial_ids]
    content_ids = observed_rare[:n_content]
    return trivial_ids, content_ids


class SyntheticBiasedMDM(nn.Module):
    """Lightweight deterministic mock MDM exhibiting Rigid Boundary & Trivial Token biases.

    Returns ``SimpleNamespace(logits=...)`` matching Hugging Face ``AutoModel`` outputs.
    """

    def __init__(
        self,
        prompt_len: int,
        gen_length: int,
        trivial_ids: Sequence[int],
        content_ids: Sequence[int],
        vocab_size: int = 2048,
        mask_id: int = 2047,
    ):
        super().__init__()
        self.prompt_len = prompt_len
        self.gen_length = gen_length
        self.vocab_size = vocab_size
        self.mask_id = mask_id
        self.config = SimpleNamespace(vocab_size=vocab_size)
        self.device = torch.device("cpu")

        # Build an interpretable synthetic target sequence mixing:
        # - Left boundary tokens (pos 0, 1)
        # - Right boundary tokens (last 3 positions: premature closing / EOS)
        # - Scattered interior trivial filler tokens (every 3rd position)
        # - Interior informative reasoning / content tokens
        self.target_tokens: List[int] = []
        self.token_roles: List[str] = []
        self.base_confidence: List[float] = []

        t_idx = 0
        c_idx = 0
        right_start = max(2, gen_length - max(3, gen_length // 6))
        for pos in range(gen_length):
            if pos < 2:
                # Left boundary (high confidence, informative opening token)
                tok = content_ids[c_idx % len(content_ids)]
                c_idx += 1
                role = "left_boundary"
                conf = 0.94 - 0.01 * pos
            elif pos >= right_start:
                # Right boundary (inflated U-shaped confidence, e.g. closing/EOS/punctuation)
                tok = trivial_ids[t_idx % len(trivial_ids)]
                t_idx += 1
                role = "right_boundary"
                # Confidence rises sharply toward the end of the sequence
                dist_from_end = gen_length - 1 - pos
                conf = 0.955 - 0.012 * dist_from_end
            elif pos % 3 == 2:
                # Interior trivial filler token (high background frequency, high raw confidence)
                tok = trivial_ids[t_idx % len(trivial_ids)]
                t_idx += 1
                role = "trivial"
                conf = 0.895 - 0.001 * pos
            else:
                # Interior reasoning content token (rare, high self-information, lower raw conf)
                tok = content_ids[c_idx % len(content_ids)]
                c_idx += 1
                role = "content"
                conf = 0.81 - 0.002 * pos
            self.target_tokens.append(int(tok))
            self.token_roles.append(role)
            self.base_confidence.append(float(conf))

        # Precompute static distractor logits template for speed
        self._runner_up_ids = [(tok + 17) % (vocab_size - 1) for tok in self.target_tokens]

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        # Initialize logits with low floor
        logits = torch.full((batch_size, seq_len, self.vocab_size), -18.0, dtype=torch.float32, device=device)

        # Prompt positions: keep high confidence on existing prompt tokens
        for b in range(batch_size):
            for p in range(min(self.prompt_len, seq_len)):
                tok = int(input_ids[b, p].item())
                if 0 <= tok < self.vocab_size:
                    logits[b, p, tok] = 10.0

        # Generation positions: construct exact controlled probability profiles
        gen_slice = input_ids[:, self.prompt_len : self.prompt_len + self.gen_length]
        unmasked_prefix = (gen_slice != self.mask_id).float()

        for pos in range(min(self.gen_length, seq_len - self.prompt_len)):
            seq_pos = self.prompt_len + pos
            target = self.target_tokens[pos]
            runner_up = self._runner_up_ids[pos]
            if runner_up == target:
                runner_up = (target + 1) % (self.vocab_size - 1)

            for b in range(batch_size):
                # Slight causal-context confidence gain when immediate predecessor is unmasked
                ctx_bonus = 0.015 if (pos > 0 and unmasked_prefix[b, pos - 1].item() > 0.5) else 0.0
                p1 = min(0.985, self.base_confidence[pos] + ctx_bonus)
                p2 = 0.55 * (1.0 - p1)
                rem = max(1e-6, 1.0 - p1 - p2)
                n_other = 8
                p_other = rem / n_other

                # Place exact log-probabilities so softmax recovers [p1, p2, p_other...]
                for k in range(n_other):
                    oid = (runner_up + k + 1) % (self.vocab_size - 1)
                    if oid != target and oid != runner_up:
                        logits[b, seq_pos, oid] = math.log(p_other)
                logits[b, seq_pos, runner_up] = math.log(p2)
                logits[b, seq_pos, target] = math.log(p1)

        return SimpleNamespace(logits=logits)


def _flatten_unmask_steps(orders: Dict[int, List[List[int]]], gen_length: int) -> List[int]:
    """Map each generation position ``pos`` -> 0-based step index when it was unmasked."""
    step_of_pos = [-1] * gen_length
    step_idx = 0
    for block_key in sorted(orders.keys()):
        for positions in orders[block_key]:
            for pos in positions:
                if 0 <= pos < gen_length and step_of_pos[pos] == -1:
                    step_of_pos[pos] = step_idx
            step_idx += 1
    return step_of_pos


def _spearman_corr(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Spearman rank correlation with pure NumPy (no scipy dependency)."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.size < 2:
        return 0.0
    rx = np.argsort(np.argsort(x_arr)).astype(np.float64)
    ry = np.argsort(np.argsort(y_arr)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 0 else 0.0


def compute_trajectory_metrics(
    step_of_pos: List[int],
    token_roles: Sequence[str],
    target_tokens: Sequence[int],
    bg_freq: torch.Tensor,
) -> Dict[str, float]:
    """Compute quantitative bias metrics for an unmasking trajectory."""
    gen_length = len(step_of_pos)
    ordered_positions = sorted(range(gen_length), key=lambda p: (step_of_pos[p], p))

    # 1. Early right-boundary leak: fraction of first-quarter unmasked tokens coming from final quarter
    first_q = ordered_positions[: max(1, gen_length // 4)]
    right_cutoff = gen_length - max(1, gen_length // 4)
    right_boundary_leak = sum(1 for p in first_q if p >= right_cutoff) / len(first_q)

    # 2. Early trivial-token ratio: fraction of first-half unmasked tokens that are trivial/right-boundary
    first_half = ordered_positions[: max(1, gen_length // 2)]
    early_trivial_ratio = sum(
        1 for p in first_half if token_roles[p] in ("trivial", "right_boundary")
    ) / len(first_half)

    # 3. Left-to-right alignment (Spearman rho between unmask step and position)
    ltr_corr = _spearman_corr(step_of_pos, list(range(gen_length)))

    # 4. Mean self-information (-log f_bg) of first-half unmasked tokens (nats)
    early_self_info = float(
        np.mean(
            [
                -math.log(float(bg_freq[target_tokens[p]].item()) + 1e-9)
                for p in first_half
            ]
        )
    )

    return {
        "right_boundary_leak_pct": 100.0 * right_boundary_leak,
        "early_trivial_pct": 100.0 * early_trivial_ratio,
        "ltr_spearman_rho": ltr_corr,
        "early_self_info_nats": early_self_info,
    }


def render_ascii_trajectory(step_of_pos: List[int], height: int = 8) -> List[str]:
    """Render a compact cumulative unmasking heatmap (rows = denoising progress, cols = position)."""
    gen_length = len(step_of_pos)
    max_step = max(step_of_pos) if step_of_pos else 1
    lines = []
    for row in range(height):
        cutoff = ((row + 1) / height) * (max_step + 1) - 1e-6
        bar = "".join("#" if s <= cutoff else "." for s in step_of_pos)
        pct = int(round(100 * (row + 1) / height))
        lines.append(f"  {pct:3d}% |{bar}|")
    return lines


def _save_trajectory_plot(
    trajectories: Dict[str, List[int]],
    gen_length: int,
    save_path: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = [
        ("original", "Confidence (Original)"),
        ("entropy", "Entropy"),
        ("margin", "Margin"),
        ("uncode_l0.25", "UNCODE (λ=0.25)"),
    ]
    fig, axes = plt.subplots(1, len(selected), figsize=(13.5, 3.3), sharey=True)
    for ax, (key, title) in zip(axes, selected):
        steps = trajectories[key]
        max_step = max(steps) + 1
        mat = np.zeros((max_step, gen_length), dtype=np.float32)
        for pos, st in enumerate(steps):
            mat[st:, pos] = 1.0
        ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0, origin="upper")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Token Position")
    axes[0].set_ylabel("Denoising Step")
    fig.suptitle("UNCODE Zero-GPU Decoding Trajectory Comparison (U-shape → Debiased)", fontsize=12)
    fig.tight_layout()
    parent = os.path.dirname(os.path.abspath(save_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_demo(
    corpus: str = "llada",
    gen_length: int = 24,
    steps: int = 24,
    alpha: float = 10.0,
    save_plot: Optional[str] = None,
    as_json: bool = False,
) -> Dict[str, object]:
    """Execute the zero-GPU UNCODE debiasing demonstration and return structured results."""
    t0 = time.perf_counter()
    torch.manual_seed(42)

    corpus_summary: Dict[str, Dict[str, object]] = {}
    for backbone in ("llada", "dream"):
        path = get_default_baseline_path(backbone)
        if os.path.exists(path):
            prior = load_baseline_prior(path, device="cpu")
            corpus_summary[backbone] = {
                "path": os.path.basename(path),
                "vocab_tensor_len": int(prior.shape[0]),
                "max_freq": float(prior.max().item()),
                "min_freq": float(prior.min().item()),
            }

    temp_corpus_file = None
    if corpus == "synthetic":
        # Pure in-memory synthetic fallback (works even without data/ directory)
        vocab_size = 2048
        counts = {str(i): 50000 if i < 16 else 5 for i in range(vocab_size - 1)}
        payload = {"num_token": sum(counts.values()), "p_baseline_dict": counts}
        fd, temp_corpus_file = tempfile.mkstemp(prefix="uncode_demo_", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        active_baseline_path = temp_corpus_file
    else:
        active_baseline_path = get_default_baseline_path(corpus)
        if not os.path.exists(active_baseline_path):
            raise FileNotFoundError(
                f"Bundled reference corpus not found at '{active_baseline_path}'. "
                "Run from the UNCODE repository or pass --corpus synthetic."
            )

    try:
        bg_freq = load_baseline_prior(active_baseline_path, device="cpu")
        vocab_size = 2048
        mask_id = vocab_size - 1
        trivial_ids, content_ids = _select_corpus_tokens(bg_freq, vocab_limit=vocab_size)

        prompt_len = 4
        model = SyntheticBiasedMDM(
            prompt_len=prompt_len,
            gen_length=gen_length,
            trivial_ids=trivial_ids,
            content_ids=content_ids,
            vocab_size=vocab_size,
            mask_id=mask_id,
        )
        prompt = torch.tensor([[content_ids[0], content_ids[1], content_ids[2], content_ids[3]]], dtype=torch.long)

        # Direct point-wise UNCODE score illustration on equal probability p=0.90
        sample_probs = torch.tensor([[0.90, 0.90, 0.90, 0.90]], dtype=torch.float32)
        sample_ids = torch.tensor([[trivial_ids[0], content_ids[0], trivial_ids[0], content_ids[0]]], dtype=torch.long)
        score_l0 = pc_sampler_function(sample_probs, sample_ids, lambda_val=0.0, alpha=alpha, bg_freq_tensor=bg_freq)[0]
        score_l25 = pc_sampler_function(sample_probs, sample_ids, lambda_val=0.25, alpha=alpha, bg_freq_tensor=bg_freq)[0]

        methods = [
            ("original", "Confidence (Original)", lambda: generate(model, prompt, steps=steps, gen_length=gen_length, block_length=gen_length, mask_id=mask_id, return_order=True)),
            ("entropy", "Entropy", lambda: generate_with_entropy(model, prompt, steps=steps, gen_length=gen_length, block_length=gen_length, mask_id=mask_id, return_order=True)),
            ("margin", "Margin", lambda: generate_with_margin(model, prompt, steps=steps, gen_length=gen_length, block_length=gen_length, mask_id=mask_id, return_order=True)),
            ("uncode_l0.0", "UNCODE (λ=0.0, Sudoku)", lambda: generate_with_pc_sampler(model, prompt, steps=steps, gen_length=gen_length, block_length=gen_length, lambd=0.0, alpha=alpha, baseline_name=active_baseline_path, mask_id=mask_id, return_order=True)),
            ("uncode_l0.25", "UNCODE (λ=0.25, Default)", lambda: generate_with_pc_sampler(model, prompt, steps=steps, gen_length=gen_length, block_length=gen_length, lambd=0.25, alpha=alpha, baseline_name=active_baseline_path, mask_id=mask_id, return_order=True)),
            ("uncode_l0.5", "UNCODE (λ=0.5, Countdown)", lambda: generate_with_pc_sampler(model, prompt, steps=steps, gen_length=gen_length, block_length=gen_length, lambd=0.5, alpha=alpha, baseline_name=active_baseline_path, mask_id=mask_id, return_order=True)),
            ("linear_l0.25", "Linear-Position (λ=0.25)", lambda: generate_with_linear_position(model, prompt, steps=steps, gen_length=gen_length, block_length=gen_length, lambd=0.25, alpha=alpha, baseline_name=active_baseline_path, mask_id=mask_id, return_order=True)),
        ]

        trajectories: Dict[str, List[int]] = {}
        metrics_by_method: Dict[str, Dict[str, float]] = {}
        labels_by_method: Dict[str, str] = {}

        for key, label, runner in methods:
            out_tokens, orders = runner()
            assert not (out_tokens == mask_id).any(), f"{key} left masked tokens!"
            step_of_pos = _flatten_unmask_steps(orders, gen_length)
            trajectories[key] = step_of_pos
            labels_by_method[key] = label
            metrics_by_method[key] = compute_trajectory_metrics(
                step_of_pos, model.token_roles, model.target_tokens, bg_freq
            )

        if save_plot:
            _save_trajectory_plot(trajectories, gen_length, save_plot)
    finally:
        if temp_corpus_file and os.path.exists(temp_corpus_file):
            os.remove(temp_corpus_file)

    elapsed = time.perf_counter() - t0
    summary = {
        "corpus": corpus,
        "gen_length": gen_length,
        "steps": steps,
        "alpha": alpha,
        "elapsed_seconds": round(elapsed, 4),
        "bundled_corpora": corpus_summary,
        "pointwise_calibration": {
            "trivial_token_id": trivial_ids[0],
            "trivial_bg_freq": float(bg_freq[trivial_ids[0]].item()),
            "content_token_id": content_ids[0],
            "content_bg_freq": float(bg_freq[content_ids[0]].item()),
            "score_lambda_0": [round(float(v), 3) for v in score_l0.tolist()],
            "score_lambda_0.25": [round(float(v), 3) for v in score_l25.tolist()],
        },
        "metrics": metrics_by_method,
        "trajectories": trajectories,
    }

    if as_json:
        print(json.dumps(summary, indent=2))
        return summary

    print("=" * 78)
    print(" UNCODE Zero-GPU CPU Demo — Debiasing Masked Diffusion Decoding")
    print("=" * 78)
    if corpus_summary:
        print("\n[1] Bundled Reference Corpora Loaded on CPU:")
        for name, info in corpus_summary.items():
            print(
                f"  - {name:5s} ({info['path']}): vocab_tensor={info['vocab_tensor_len']:,}, "
                f"max_f_bg={info['max_freq']:.5f}, floor_f_bg={info['min_freq']:.2e}"
            )

    pc = summary["pointwise_calibration"]
    print(f"\n[2] Calibrated Confidence & Positional Decay (active corpus: {corpus}, α={alpha}):")
    print(
        f"  Equal raw confidence p=0.90 at positions [0, 1, 2, 3] for "
        f"[trivial(#{pc['trivial_token_id']}, f={pc['trivial_bg_freq']:.4f}), "
        f"content(#{pc['content_token_id']}, f={pc['content_bg_freq']:.2e}), trivial, content]:"
    )
    print(f"    λ=0.00 (frequency calibration only): {pc['score_lambda_0']}")
    print(f"    λ=0.25 (frequency + exp(-λ·pos))   : {pc['score_lambda_0.25']}")

    print(f"\n[3] Decoding Bias Diagnostics on Synthetic Biased MDM (L={gen_length}, steps={steps}):")
    header = (
        f"  {'Sampler':<28s} | {'Right-Edge Leak':>15s} | {'Early Trivial':>13s} | "
        f"{'L→R Spearman ρ':>14s} | {'Early Info':>10s}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for key, label, _ in methods:
        m = metrics_by_method[key]
        print(
            f"  {label:<28s} | {m['right_boundary_leak_pct']:14.1f}% | "
            f"{m['early_trivial_pct']:12.1f}% | {m['ltr_spearman_rho']:+14.3f} | "
            f"{m['early_self_info_nats']:8.2f} nats"
        )

    print("\n[4] Cumulative Unmasking Trajectory (# = unmasked, . = [MASK], left→right = pos 0..L-1):")
    print("  Confidence (Original) — U-shaped Rigid Boundary Bias:")
    for line in render_ascii_trajectory(trajectories["original"], height=6):
        print(line)
    print("  UNCODE (λ=0.25) — Debiased Left-to-Right Content-First Progression:")
    for line in render_ascii_trajectory(trajectories["uncode_l0.25"], height=6):
        print(line)

    if save_plot:
        print(f"\nSaved trajectory comparison plot to: {save_plot}")
    print(f"\nCompleted on CPU in {elapsed:.2f}s (0 GPU, 0 model downloads).")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the zero-GPU CPU demonstration of UNCODE decoding debiasing."
    )
    parser.add_argument(
        "--corpus",
        choices=["llada", "dream", "synthetic"],
        default="llada",
        help="Reference corpus prior to use (default: llada).",
    )
    parser.add_argument("--gen-length", type=int, default=24, help="Synthetic sequence length (default: 24).")
    parser.add_argument("--steps", type=int, default=24, help="Denoising steps (default: 24).")
    parser.add_argument("--alpha", type=float, default=10.0, help="Self-information cap α (default: 10.0).")
    parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        help="Optional PNG path to save a 4-panel trajectory heatmap (requires matplotlib).",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON summary.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_demo(
        corpus=args.corpus,
        gen_length=args.gen_length,
        steps=args.steps,
        alpha=args.alpha,
        save_plot=args.save_plot,
        as_json=args.json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
