"""CPU-only, zero-network unit & regression test suite for UNCODE."""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.generate as gen
import uncode
from utils.calculate_p_baseline import compute_token_frequencies
from utils.eval_utils import (
    eval_countdown,
    eval_humaneval,
    eval_math500,
    eval_mbpp,
    eval_sudoku,
    load_dataset,
    query_extract,
)
from utils.load_json_or_jsonl import load_json_or_jsonl


# ---------------------------------------------------------------------------
# Lightweight CPU mock MDM for deterministic zero-download generation tests
# ---------------------------------------------------------------------------


class TinyMockMDM(nn.Module):
    """Minimal CPU mock MDM with configurable per-position confidence profile."""

    def __init__(self, vocab_size: int = 64, mask_id: int = 63, high_conf_suffix: bool = False):
        super().__init__()
        self.vocab_size = vocab_size
        self.mask_id = mask_id
        self.high_conf_suffix = high_conf_suffix
        self.config = SimpleNamespace(vocab_size=vocab_size)
        self.device = torch.device("cpu")

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        batch_size, seq_len = input_ids.shape
        logits = torch.full((batch_size, seq_len, self.vocab_size), -6.0, dtype=torch.float32, device=input_ids.device)
        for pos in range(seq_len):
            target_tok = (pos * 3 + 5) % (self.vocab_size - 1)
            runner_up = (target_tok + 1) % (self.vocab_size - 1)
            if self.high_conf_suffix:
                # Deliberately make later positions much sharper/higher-confidence
                # to catch any semi-AR future-block masking leak.
                peak = 1.5 + 0.8 * pos
            else:
                peak = 3.0 + 0.1 * (pos % 7)
            logits[:, pos, target_tok] = peak
            logits[:, pos, runner_up] = 0.2
        return SimpleNamespace(logits=logits)


def _write_tiny_baseline(path: Path, vocab_size: int = 64, key_name: str = "p_baseline_dict") -> Path:
    counts = {str(i): (5000 if i % 4 == 0 else 10) for i in range(vocab_size - 1)}
    payload = {"num_token": sum(counts.values()), key_name: counts}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. JSON / JSONL loading & dataset / evaluator regressions
# ---------------------------------------------------------------------------


def test_load_json_or_jsonl_single_line_jsonl_returns_list(tmp_path: Path):
    one_line = tmp_path / "one_example.jsonl"
    record = {"problem": "What is 2+2?", "answer": "4"}
    one_line.write_text(json.dumps(record) + "\n", encoding="utf-8")

    loaded = load_json_or_jsonl(one_line)
    assert isinstance(loaded, list), f"1-line .jsonl must return list, got {type(loaded)}"
    assert len(loaded) == 1
    assert loaded[0] == record


def test_load_json_or_jsonl_multiline_and_empty_jsonl(tmp_path: Path):
    multi = tmp_path / "multi.jsonl"
    recs = [{"id": 1}, {"id": 2}, {"id": 3}]
    multi.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    assert load_json_or_jsonl(multi) == recs

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n  \n", encoding="utf-8")
    assert load_json_or_jsonl(empty) == []


def test_load_json_or_jsonl_json_array_and_object(tmp_path: Path):
    arr_file = tmp_path / "arr.json"
    arr_file.write_text(json.dumps([{"a": 1}, {"a": 2}]), encoding="utf-8")
    assert load_json_or_jsonl(arr_file) == [{"a": 1}, {"a": 2}]

    obj_file = tmp_path / "obj.json"
    obj_file.write_text(json.dumps({"num_token": 100, "p_baseline_dict": {"1": 10}}), encoding="utf-8")
    loaded_obj = load_json_or_jsonl(obj_file)
    assert isinstance(loaded_obj, dict)
    assert loaded_obj["num_token"] == 100


def test_load_dataset_one_example_math500_smoke(tmp_path: Path):
    """Regression test for the exact 1-example README smoke test (`head -n 1 math500.jsonl`)."""
    first_line = (REPO_ROOT / "data" / "math500.jsonl").read_text(encoding="utf-8").splitlines()[0]
    one_example = tmp_path / "one-example.jsonl"
    one_example.write_text(first_line + "\n", encoding="utf-8")

    ds = load_dataset(str(one_example), "math500")
    assert isinstance(ds, list)
    assert len(ds) == 1
    assert isinstance(ds[0], dict)
    prompt = query_extract(ds[0], "math500")
    assert isinstance(prompt, str) and len(prompt) > 50


@pytest.mark.parametrize(
    "task,filename",
    [
        ("humaneval", "humaneval.jsonl"),
        ("mbpp", "sanitized-mbpp.json"),
        ("math500", "math500.jsonl"),
        ("countdown", "countdown.jsonl"),
        ("sudoku", "sudoku.csv"),
        ("gsm8k", "gsm8k.jsonl"),
        ("gpqa", "gpqa.jsonl"),
    ],
)
def test_all_seven_bundled_datasets_load_and_extract_query(task: str, filename: str):
    ds = load_dataset(str(REPO_ROOT / "data" / filename), task)
    assert isinstance(ds, list) and len(ds) > 0
    prompt = query_extract(ds[0], task)
    assert isinstance(prompt, str) and len(prompt) > 10


def test_eval_writers_auto_create_parent_dirs(tmp_path: Path):
    args = Namespace(mode="pc_sampler", lambd=0.25)

    # Countdown
    cd_out = tmp_path / "nested" / "countdown" / "out.txt"
    eval_countdown(["The answer is: 1+2=3"], [{"output": "1+2=3"}], str(cd_out), args)
    assert cd_out.exists()
    assert "Total Accuracy: 1.0" in cd_out.read_text(encoding="utf-8")

    # MATH-500
    math_out = tmp_path / "nested" / "math500" / "out.txt"
    eval_math500([r"Therefore $\boxed{42}$."], [{"answer": "42"}], str(math_out), args)
    assert math_out.exists()
    assert "Total Accuracy: 1.0" in math_out.read_text(encoding="utf-8")

    # Sudoku
    sud_out = tmp_path / "nested" / "sudoku" / "out.txt"
    eval_sudoku(["<answer>1234</answer>"], [{"Solution": "1234"}], str(sud_out), args)
    assert sud_out.exists()
    assert "Total Accuracy: 1.0" in sud_out.read_text(encoding="utf-8")

    # HumanEval
    he_dir = tmp_path / "nested" / "humaneval"
    eval_humaneval(
        ["```python\ndef add(a, b):\n    return a + b\n```"],
        [{"prompt": "def add(a, b):\n", "entry_point": "add", "test": "def check(fn): assert fn(1, 2) == 3"}],
        str(he_dir),
    )
    assert (he_dir / "1.py").exists()

    # MBPP
    mbpp_dir = tmp_path / "nested" / "mbpp"
    eval_mbpp(
        ["```python\ndef square(x):\n    return x * x\n```"],
        [{"task_id": 7, "prompt": "square x", "test_list": ["assert square(3) == 9"]}],
        str(mbpp_dir),
    )
    assert (mbpp_dir / "test_index_7.py").exists()


def test_judge_python_code_auto_creates_output_dir(tmp_path: Path):
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "ok.py").write_text("assert 2 + 2 == 4\n", encoding="utf-8")
    (code_dir / "fail.py").write_text("assert 2 + 2 == 5\n", encoding="utf-8")
    out_txt = tmp_path / "deep" / "summary" / "judge.txt"

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "utils" / "judge_python_code.py"),
            "--folder_path",
            str(code_dir),
            "--output_path",
            str(out_txt),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_txt.exists()
    content = out_txt.read_text(encoding="utf-8")
    assert "Total files: 2" in content
    assert "Successful files: 1" in content
    assert "Accuracy: 50.00%" in content


# ---------------------------------------------------------------------------
# 2. Reference corpus loading (LLaDA, Dream, dual schema, cache isolation)
# ---------------------------------------------------------------------------


def test_load_baseline_llada_and_dream_bundled_corpora():
    gen.clear_baseline_cache()

    llada_path = REPO_ROOT / "data" / "baseline" / "reference_corpus_llada.json"
    dream_path = REPO_ROOT / "data" / "baseline" / "reference_corpus_dream.json"

    llada_prior = gen.load_baseline(None, llada_path, device="cpu")
    assert llada_prior.shape[0] >= 126464
    assert torch.isfinite(llada_prior).all()
    assert (llada_prior > 0).all()
    # Token 198 has count 76,337,931 out of 1,677,991,882
    assert math.isclose(llada_prior[198].item(), 76337931 / 1677991882, rel_tol=1e-5)

    # Dream corpus has max_id=150431 — previously crashed with hardcoded 126464!
    dream_prior = gen.load_baseline(None, dream_path, device="cpu")
    assert dream_prior.shape[0] >= 150432
    assert torch.isfinite(dream_prior).all()
    assert (dream_prior > 0).all()
    assert math.isclose(dream_prior[17].item(), 1463236 / 37641195, rel_tol=1e-5)
    assert dream_prior[150431].item() >= 1.0 / 37641195

    # Cache isolation: reloading LLaDA must still return the LLaDA tensor, not Dream!
    llada_again = gen.load_baseline(None, llada_path, device="cpu")
    assert llada_again.shape == llada_prior.shape
    assert torch.equal(llada_again, llada_prior)
    assert dream_prior.shape[0] != llada_prior.shape[0]


def test_load_baseline_accepts_both_key_schemas(tmp_path: Path):
    gen.clear_baseline_cache()
    p1 = _write_tiny_baseline(tmp_path / "schema_p.json", vocab_size=32, key_name="p_baseline_dict")
    p2 = _write_tiny_baseline(tmp_path / "schema_t.json", vocab_size=32, key_name="token_frequency_dict")

    t1 = gen.load_baseline(None, p1, vocab_size=32, device="cpu")
    t2 = gen.load_baseline(None, p2, vocab_size=32, device="cpu")
    assert t1.shape == (32,)
    assert torch.allclose(t1, t2)


def test_load_baseline_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        gen.load_baseline(None, "/nonexistent/path/definitely_missing_corpus.json", device="cpu")


# ---------------------------------------------------------------------------
# 3. Core UNCODE scoring functions
# ---------------------------------------------------------------------------


def test_pc_sampler_exact_formula_alpha_clamp_and_lambda_decay():
    bg = torch.tensor([0.5, 0.05, 1e-6, 1e-8], dtype=torch.float32)
    probs = torch.tensor([[0.8, 0.8, 0.8, 0.8]], dtype=torch.float32)
    token_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)

    # Exact formula check with alpha=10.0, lambda=0.25
    lam = 0.25
    alpha = 10.0
    scores = gen.pc_sampler_function(probs, token_ids, lambda_val=lam, alpha=alpha, bg_freq_tensor=bg)
    assert scores.shape == (1, 4)

    expected = []
    for pos, tid in enumerate([0, 1, 2, 3]):
        ce = min(-0.8 * math.log(bg[tid].item() + 1e-9), alpha)
        expected.append(math.exp(-lam * pos) * ce)
    assert torch.allclose(scores[0], torch.tensor(expected, dtype=torch.float32), atol=1e-5)

    # Alpha clamp saturation test
    scores_clamped = gen.pc_sampler_function(probs, token_ids, lambda_val=0.0, alpha=2.0, bg_freq_tensor=bg)
    assert torch.all(scores_clamped <= 2.0 + 1e-6)

    # Rare token strictly outranks trivial token at equal confidence & position (lambda=0)
    assert scores_clamped[0, 2] > scores_clamped[0, 0]

    # Strict positional decay monotonicity when tokens & probs are identical
    same_ids = torch.tensor([[1, 1, 1, 1]], dtype=torch.long)
    dec = gen.pc_sampler_function(probs, same_ids, lambda_val=0.3, alpha=10.0, bg_freq_tensor=bg)[0]
    assert dec[0] > dec[1] > dec[2] > dec[3]


def test_scoring_functions_raise_value_error_on_invalid_shapes():
    bg = torch.full((16,), 0.05)
    probs = torch.ones((1, 4))
    bad_ids = torch.ones((1, 5), dtype=torch.long)

    with pytest.raises(ValueError):
        gen.pc_sampler_function(probs, bad_ids, lambda_val=0.25, alpha=10.0, bg_freq_tensor=bg)
    with pytest.raises(ValueError):
        gen.linear_position(probs, bad_ids, lambda_val=0.25, alpha=10.0, bg_freq_tensor=bg)
    with pytest.raises(ValueError):
        gen.entropy_function(torch.ones((1, 4)))
    with pytest.raises(ValueError):
        gen.margin_function(torch.ones((1, 4)))


def test_linear_position_returns_2d_shape_for_single_and_multi_batch():
    bg = torch.full((16,), 0.05)
    for b in (1, 3):
        probs = torch.linspace(0.2, 0.9, b * 6).view(b, 6)
        ids = torch.arange(b * 6).view(b, 6) % 16
        out = gen.linear_position(probs, ids, lambda_val=0.25, alpha=10.0, bg_freq_tensor=bg)
        assert out.shape == (b, 6)
        assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# 4. End-to-end generation tests across ALL 8 modes on tiny CPU mock MDM
# ---------------------------------------------------------------------------


def test_all_eight_generation_modes_on_cpu_mock_mdm(tmp_path: Path):
    gen.clear_baseline_cache()
    baseline = _write_tiny_baseline(tmp_path / "tiny_corpus.json", vocab_size=64)
    model = TinyMockMDM(vocab_size=64, mask_id=63)
    prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    gen_len = 8
    steps = 8

    # 1. original
    x_orig, ord_orig = gen.generate(
        model, prompt, steps=steps, gen_length=gen_len, block_length=4, mask_id=63, return_order=True
    )
    # 2. pc_sampler (with tiny corpus)
    x_pc, ord_pc = gen.generate_with_pc_sampler(
        model, prompt, steps=steps, gen_length=gen_len, block_length=4, lambd=0.25, alpha=10.0,
        baseline_name=str(baseline), mask_id=63, return_order=True,
    )
    # 2b. pc_sampler with real Dream corpus (max_id=150431) in same process!
    x_pc_dream = gen.generate_with_pc_sampler(
        model, prompt, steps=steps, gen_length=gen_len, block_length=gen_len, lambd=0.25, alpha=10.0,
        baseline_name=str(REPO_ROOT / "data" / "baseline" / "reference_corpus_dream.json"), mask_id=63,
    )
    # 3. linear
    x_lin, ord_lin = gen.generate_with_linear_position(
        model, prompt, steps=steps, gen_length=gen_len, block_length=4, lambd=0.25, alpha=10.0,
        baseline_name=str(baseline), mask_id=63, return_order=True,
    )
    # 4. entropy
    x_ent, ord_ent = gen.generate_with_entropy(
        model, prompt, steps=steps, gen_length=gen_len, block_length=4, mask_id=63, return_order=True
    )
    # 5. margin
    x_mar, ord_mar = gen.generate_with_margin(
        model, prompt, steps=steps, gen_length=gen_len, block_length=4, mask_id=63, return_order=True
    )
    # 6. eb_sampler
    x_eb = gen.generate_with_eb_sampler(model, prompt, gamma=0.1, gen_length=gen_len, mask_id=63)
    # 7. fast_dllm (threshold=None, threshold=0.9, factor=1.0)
    x_fd_steps, nfe_steps = gen.generate_with_fast_dllm(
        model, prompt, steps=steps, gen_length=gen_len, block_length=4, mask_id=63, threshold=None
    )
    x_fd_thresh, nfe_thresh = gen.generate_with_fast_dllm(
        model, prompt, steps=steps, gen_length=gen_len, block_length=4, mask_id=63, threshold=0.9
    )
    x_fd_factor, nfe_factor = gen.generate_with_fast_dllm(
        model, prompt, steps=steps, gen_length=gen_len, block_length=4, mask_id=63, factor=1.0
    )
    assert nfe_steps >= 1 and nfe_thresh >= 1 and nfe_factor >= 1
    # 8. remdm (specifically with tokenizer=None — regression for AttributeError!)
    x_remdm = gen.generate_with_remdm(
        model, prompt, gen_length=gen_len, init_unmask_ratio=0.75, unmask_k=1, loop_steps=4,
        mask_id=63, tokenizer=None,
    )

    all_outputs = [
        x_orig, x_pc, x_pc_dream, x_lin, x_ent, x_mar, x_eb, x_fd_steps, x_fd_thresh, x_fd_factor, x_remdm
    ]
    for x in all_outputs:
        assert x.shape == (1, prompt.shape[1] + gen_len)
        assert torch.equal(x[:, : prompt.shape[1]], prompt)
        assert not (x == 63).any(), "Generated sequence still contains [MASK] token!"

    # Verify return_order covers every generation position [0..gen_len-1] exactly once
    for name, orders in [
        ("original", ord_orig),
        ("pc_sampler", ord_pc),
        ("linear", ord_lin),
        ("entropy", ord_ent),
        ("margin", ord_mar),
    ]:
        seen = [pos for blk in sorted(orders.keys()) for step_list in orders[blk] for pos in step_list]
        assert sorted(seen) == list(range(gen_len)), f"{name} orders mismatch: {seen}"


def test_semi_ar_entropy_and_margin_do_not_leak_into_future_blocks():
    """Regression test for src/generate.py:470-474 & 530-534 future-block mask leak."""
    model = TinyMockMDM(vocab_size=64, mask_id=63, high_conf_suffix=True)
    prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    for fn in (gen.generate_with_entropy, gen.generate_with_margin):
        x, orders = fn(
            model, prompt, steps=8, gen_length=8, block_length=4, mask_id=63, return_order=True
        )
        assert not (x == 63).any()
        block1_positions = {p for step_list in orders[1] for p in step_list}
        block2_positions = {p for step_list in orders[2] for p in step_list}
        assert block1_positions == {0, 1, 2, 3}, f"{fn.__name__} leaked out of block 1: {block1_positions}"
        assert block2_positions == {4, 5, 6, 7}, f"{fn.__name__} leaked out of block 2: {block2_positions}"


def test_cfg_scale_positive_runs_cleanly(tmp_path: Path):
    baseline = _write_tiny_baseline(tmp_path / "cfg_corpus.json", vocab_size=64)
    model = TinyMockMDM(vocab_size=64, mask_id=63)
    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)

    x1 = gen.generate(model, prompt, steps=4, gen_length=4, block_length=4, cfg_scale=1.5, mask_id=63)
    x2 = gen.generate_with_pc_sampler(
        model, prompt, steps=4, gen_length=4, block_length=4, cfg_scale=1.5,
        baseline_name=str(baseline), mask_id=63,
    )
    x3 = gen.generate_with_remdm(
        model, prompt, gen_length=4, init_unmask_ratio=0.75, unmask_k=1, loop_steps=2,
        cfg_scale=1.5, mask_id=63, tokenizer=None,
    )
    for x in (x1, x2, x3):
        assert not (x == 63).any()


# ---------------------------------------------------------------------------
# 5. Eval wrapper & CLI utility regression checks
# ---------------------------------------------------------------------------


def test_eval_llada_fast_dllm_signature_and_accelerator_guards():
    eval_llada_src = (REPO_ROOT / "scripts" / "eval_llada.py").read_text(encoding="utf-8")
    eval_llada_remdm_src = (REPO_ROOT / "scripts" / "eval_llada_remdm.py").read_text(encoding="utf-8")

    # Must parse cleanly as Python AST
    tree = ast.parse(eval_llada_src)
    ast.parse(eval_llada_remdm_src)

    # Check generate_with_fast_dllm call uses `threshold=` (never broken `thread=`)
    fast_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "generate_with_fast_dllm"
    ]
    assert len(fast_calls) == 1
    kw_names = {kw.arg for kw in fast_calls[0].keywords}
    assert "threshold" in kw_names
    assert "thread" not in kw_names

    # Check tuple unpacking for Fast-dLLM and accelerator guard in both harnesses
    assert "isinstance(generated_answer, tuple)" in eval_llada_src
    assert "if self.accelerator is not None:" in eval_llada_src
    assert "if self.accelerator is not None:" in eval_llada_remdm_src
    assert "reference_corpus_llada.json" in eval_llada_src
    assert "tokenizer=self.tokenizer" in eval_llada_remdm_src


def test_eval_py_mbpp_missing_entry_point_safe_and_cwd_defaults():
    import scripts.eval as eval_mod
    import scripts.eval_remdm as eval_remdm_mod

    mbpp_samples = load_dataset(str(REPO_ROOT / "data" / "sanitized-mbpp.json"), "mbpp")
    assert "entry_point" not in mbpp_samples[0]

    formatted = eval_mod._format_mbpp_answer("```python\ndef f(x):\n    return x\n```", mbpp_samples[0], True)
    assert "def f(x):" in formatted
    formatted_no_fence = eval_mod._format_mbpp_answer("def f(x):\n    return x\n", mbpp_samples[0], True)
    assert "def f(x):" in formatted_no_fence

    eval_args = eval_mod.build_arg_parser().parse_args([])
    assert os.path.exists(eval_args.data_path)
    assert os.path.exists(eval_args.baseline_name)
    assert eval_args.device in ("cpu", "cuda:0")

    remdm_args = eval_remdm_mod.build_arg_parser().parse_args([])
    assert os.path.exists(remdm_args.data_path)
    assert remdm_args.device in ("cpu", "cuda:0")


def test_calculate_p_baseline_roundtrip_with_load_baseline(tmp_path: Path):
    class SimpleTok:
        def encode(self, text: str, add_special_tokens: bool = False):
            return [abs(hash(w)) % 100 for w in text.split()]

    corpus_jsonl = tmp_path / "mini.jsonl"
    corpus_jsonl.write_text(
        json.dumps({"prompt": "alpha beta", "response": "gamma alpha"}) + "\n"
        + json.dumps({"prompt": "delta beta", "response": "alpha epsilon"}) + "\n"
        + json.dumps({"prompt": "ignored third line", "response": "should skip"}) + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "out" / "baseline.json"
    result = compute_token_frequencies(
        tokenizer=SimpleTok(),
        jsonl_file_path=str(corpus_jsonl),
        keys_to_process=["prompt", "response"],
        output_json_path=str(out_json),
        num_workers=2,
        max_samples=2,
        model_name="mock-tok",
        show_progress=False,
    )
    assert out_json.exists()
    assert result["num_token"] == 8
    assert result["metadata"]["samples_processed"] == 2

    prior = gen.load_baseline(None, out_json, vocab_size=100, device="cpu")
    assert prior.shape == (100,)
    assert torch.isfinite(prior).all()


# ---------------------------------------------------------------------------
# 6. Shell script syntax, hygiene, and CPU demo smoke test
# ---------------------------------------------------------------------------


def test_all_shell_scripts_pass_bash_n_and_avoid_hardcoded_multi_gpu():
    sh_files = sorted((REPO_ROOT / "scripts").glob("*.sh"))
    assert len(sh_files) >= 9
    for sh in sh_files:
        proc = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
        assert proc.returncode == 0, f"bash -n failed for {sh.name}: {proc.stderr}"
        text = sh.read_text(encoding="utf-8")
        assert "set -euo pipefail" in text, f"{sh.name} missing set -euo pipefail"
        for bad_gpu in ("cuda:3", "cuda:4", "cuda:5", "cuda:6", "cuda:7"):
            assert bad_gpu not in text, f"{sh.name} still hardcodes {bad_gpu}"


def test_data_files_have_no_crlf_endings():
    for fname in ("countdown.jsonl", "sudoku.csv"):
        raw = (REPO_ROOT / "data" / fname).read_bytes()
        assert b"\r\n" not in raw, f"data/{fname} still contains CRLF line endings"


def test_uncode_public_facade_exports():
    assert uncode.uncode_score is gen.pc_sampler_function
    prior = uncode.load_baseline_prior(backbone="dream", device="cpu")
    assert prior.shape[0] >= 150432


def test_eval_py_generate_dispatch_all_mdm_modes_with_mock_tokenizer(tmp_path: Path):
    import scripts.eval as eval_mod

    baseline = _write_tiny_baseline(tmp_path / "dispatch_corpus.json", vocab_size=64)
    model = TinyMockMDM(vocab_size=64, mask_id=63)

    class MockTokenizer:
        def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
            return messages[0]["content"]

        def __call__(self, text):
            return {"input_ids": [1, 2, 3, 4]}

        def batch_decode(self, token_ids, skip_special_tokens=True):
            return [" ".join(str(int(t)) for t in row) for row in token_ids]

    tok = MockTokenizer()
    sample = {"input": "1,2,3,6", "output": "1+2+3=6"}

    for mode in ("original", "pc_sampler", "eb_sampler", "fast_dllm", "entropy", "margin", "linear", "remdm"):
        ans = eval_mod.generate(
            model=model,
            tokenizer=tok,
            input=sample,
            task="countdown",
            steps=4,
            gen_length=4,
            block_length=4,
            temperature=0.0,
            mode=mode,
            lambd=0.25,
            alpha=10.0,
            baseline_name=str(baseline),
            thread=0.9,
            gamma=0.1,
            num_remask_tokens=1,
            mask_id=63,
            init_unmask_ratio=0.75,
            loop_steps=2,
            unmask_k=1,
        )
        assert isinstance(ans, str) and len(ans.split()) == 4
        assert "63" not in ans.split()


def test_cpu_demo_runs_fast_and_reduces_biases(tmp_path: Path):
    import importlib.util

    cmd = [sys.executable, str(REPO_ROOT / "examples" / "cpu_demo.py"), "--json"]
    plot_path = tmp_path / "trajectory.png"
    has_mpl = importlib.util.find_spec("matplotlib") is not None
    if has_mpl:
        cmd.extend(["--save-plot", str(plot_path)])

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    data = json.loads(proc.stdout)
    orig = data["metrics"]["original"]
    uncode_25 = data["metrics"]["uncode_l0.25"]
    assert uncode_25["right_boundary_leak_pct"] < orig["right_boundary_leak_pct"]
    assert uncode_25["early_trivial_pct"] < orig["early_trivial_pct"]
    assert uncode_25["ltr_spearman_rho"] > orig["ltr_spearman_rho"]
    assert uncode_25["early_self_info_nats"] > orig["early_self_info_nats"]
    if has_mpl:
        assert plot_path.exists() and plot_path.stat().st_size > 1000

    # Synthetic fallback works without touching bundled data/
    proc_syn = subprocess.run(
        [sys.executable, str(REPO_ROOT / "examples" / "cpu_demo.py"), "--corpus", "synthetic", "--gen-length", "12", "--steps", "12"],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert "Completed on CPU" in proc_syn.stdout
