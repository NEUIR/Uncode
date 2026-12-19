"""UNCODE: Unmasking Calibration for Decoding Debiasing in Masked Diffusion Models."""

import os
from typing import Optional, Union

import torch

from src.generate import (
    clear_baseline_cache,
    entropy_function,
    generate,
    generate_with_eb_sampler,
    generate_with_entropy,
    generate_with_fast_dllm,
    generate_with_linear_position,
    generate_with_margin,
    generate_with_pc_sampler,
    generate_with_remdm,
    linear_position,
    load_baseline,
    margin_function,
    pc_sampler_function,
)

__version__ = "1.0.0"

# Clean public alias matching the paper's final name
uncode_score = pc_sampler_function


def get_default_baseline_path(backbone: str = "llada") -> str:
    """Return the path to a bundled reference corpus JSON (``'llada'`` or ``'dream'``)."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    key = backbone.lower().strip()
    if key == "llada":
        candidates = [
            os.path.join(repo_root, "data", "baseline", "reference_corpus_llada.json"),
            os.path.join(repo_root, "data", "baseline", "reference_corpus.json"),
        ]
    elif key == "dream":
        candidates = [
            os.path.join(repo_root, "data", "baseline", "reference_corpus_dream.json"),
        ]
    else:
        raise ValueError(f"Unknown backbone '{backbone}'. Expected 'llada' or 'dream'.")

    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


def load_baseline_prior(
    baseline_path: Optional[Union[str, os.PathLike]] = None,
    vocab_size: Optional[int] = None,
    device: Union[str, torch.device] = "cpu",
    backbone: str = "llada",
) -> torch.Tensor:
    """Load a background token-frequency prior tensor without requiring a model instance."""
    path = os.fspath(baseline_path) if baseline_path is not None else get_default_baseline_path(backbone)
    return load_baseline(model=None, baseline_name=path, vocab_size=vocab_size, device=device)


__all__ = [
    "__version__",
    "clear_baseline_cache",
    "entropy_function",
    "generate",
    "generate_with_eb_sampler",
    "generate_with_entropy",
    "generate_with_fast_dllm",
    "generate_with_linear_position",
    "generate_with_margin",
    "generate_with_pc_sampler",
    "generate_with_remdm",
    "get_default_baseline_path",
    "linear_position",
    "load_baseline",
    "load_baseline_prior",
    "margin_function",
    "pc_sampler_function",
    "uncode_score",
]
