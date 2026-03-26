"""Tensor statistics computation engine.

All functions accept torch.Tensor and return JSON-serializable dicts.
Tensors are promoted to float32 for computation (handles BF16/FP16).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

MAX_HEATMAP_DIM = 256
MAX_LINE_POINTS = 2000


def _sanitize(obj):
    """Replace inf/nan with JSON-safe values recursively."""
    if isinstance(obj, float):
        if math.isinf(obj):
            return 1e308 if obj > 0 else -1e308
        if math.isnan(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    return obj


def compute_tensor_stats(tensor: torch.Tensor) -> dict:
    """Compute comprehensive stats for a single tensor."""
    t = tensor.float()
    flat = t.reshape(-1)

    stats = {
        "min": float(t.min()),
        "max": float(t.max()),
        "mean": float(t.mean()),
        "std": float(t.std()),
        "norm": float(torch.linalg.norm(flat)),
        "num_zeros": int((tensor == 0).sum()),
        "num_elements": int(t.numel()),
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).replace("torch.", ""),
    }

    # Histogram (100 bins)
    lo, hi = float(t.min()), float(t.max())
    if lo == hi:
        stats["histogram"] = {"bin_edges": [lo, hi], "counts": [int(t.numel())]}
    else:
        counts = torch.histc(flat, bins=100, min=lo, max=hi)
        bin_edges = torch.linspace(lo, hi, 101)
        stats["histogram"] = {
            "bin_edges": bin_edges.tolist(),
            "counts": counts.tolist(),
        }

    # Quantiles for Q-Q plot (100 evenly spaced)
    # torch.quantile fails on very large tensors, use sorted subsample
    stats["quantiles"] = _safe_quantiles(flat, 100)

    # Box plot data
    q1, median, q3 = _safe_quantiles(flat, 4)[1:4]  # 0%, 25%, 50%, 75%, 100% → pick indices 1,2,3
    iqr = q3 - q1
    stats["boxplot"] = {
        "q1": q1, "median": median, "q3": q3,
        "whisker_lo": max(lo, q1 - 1.5 * iqr),
        "whisker_hi": min(hi, q3 + 1.5 * iqr),
        "min": lo, "max": hi,
    }

    # Row/col stats (only for 2D+ tensors)
    if t.ndim >= 2:
        stats["row_stats"] = _dim_stats(t, dim=-1)
        stats["col_stats"] = _dim_stats(t, dim=0)

    # Heatmap sample (subsampled to MAX_HEATMAP_DIM x MAX_HEATMAP_DIM)
    if t.ndim >= 2:
        stats["heatmap_sample"] = _subsample_2d(t).tolist()
        stats["heatmap_shape"] = list(t.shape[-2:]) if t.ndim == 2 else list(t.shape)

    # Sparsity sample
    if t.ndim >= 2:
        zero_mask = (tensor == 0).float()
        stats["sparsity_sample"] = _subsample_2d(zero_mask).tolist()

    return _sanitize(stats)


def compute_compare_stats(tensor_a: torch.Tensor, tensor_b: torch.Tensor) -> dict:
    """Compute comparison stats between two corresponding tensors."""
    a = tensor_a.float()
    b = tensor_b.float()

    flat_a = a.reshape(-1)
    flat_b = b.reshape(-1)

    # Core comparison metrics
    cos_sim = float(F.cosine_similarity(flat_a.unsqueeze(0), flat_b.unsqueeze(0)))
    diff = a - b
    flat_diff = diff.reshape(-1)

    norm_a = float(torch.linalg.norm(flat_a))
    norm_b = float(torch.linalg.norm(flat_b))

    result = {
        "cosine_similarity": cos_sim,
        "max_abs_diff": float(diff.abs().max()),
        "mean_abs_diff": float(diff.abs().mean()),
        "norm_ratio": float(norm_b / (norm_a + 1e-12)),
    }

    # Diff histogram
    lo, hi = float(flat_diff.min()), float(flat_diff.max())
    if lo == hi:
        result["diff_histogram"] = {"bin_edges": [lo, hi], "counts": [int(flat_diff.numel())]}
    else:
        counts = torch.histc(flat_diff, bins=100, min=lo, max=hi)
        bin_edges = torch.linspace(lo, hi, 101)
        result["diff_histogram"] = {
            "bin_edges": bin_edges.tolist(),
            "counts": counts.tolist(),
        }

    # Overlaid histogram (same bin range for both)
    combined_lo = min(float(a.min()), float(b.min()))
    combined_hi = max(float(a.max()), float(b.max()))
    if combined_lo == combined_hi:
        result["overlay_histogram"] = {
            "bin_edges": [combined_lo, combined_hi],
            "counts_a": [int(flat_a.numel())],
            "counts_b": [int(flat_b.numel())],
        }
    else:
        counts_a = torch.histc(flat_a, bins=100, min=combined_lo, max=combined_hi)
        counts_b = torch.histc(flat_b, bins=100, min=combined_lo, max=combined_hi)
        bin_edges = torch.linspace(combined_lo, combined_hi, 101)
        result["overlay_histogram"] = {
            "bin_edges": bin_edges.tolist(),
            "counts_a": counts_a.tolist(),
            "counts_b": counts_b.tolist(),
        }

    # Q-Q data (quantiles of A vs B)
    result["quantiles_a"] = _safe_quantiles(flat_a, 100)
    result["quantiles_b"] = _safe_quantiles(flat_b, 100)

    # Diff heatmap
    if diff.ndim >= 2:
        result["diff_heatmap_sample"] = _subsample_2d(diff.abs()).tolist()
        result["diff_heatmap_shape"] = list(diff.shape[-2:]) if diff.ndim == 2 else list(diff.shape)

    # Per-row cosine similarity
    if a.ndim >= 2:
        a_2d = a.reshape(a.shape[0], -1)
        b_2d = b.reshape(b.shape[0], -1)
        row_cos = F.cosine_similarity(a_2d, b_2d, dim=1)
        result["per_row_cosine"] = _subsample_1d(row_cos).tolist()

    # Overlaid row/col norms
    if a.ndim >= 2:
        result["row_norms_a"] = _subsample_1d(torch.linalg.norm(a.reshape(a.shape[0], -1), dim=1)).tolist()
        result["row_norms_b"] = _subsample_1d(torch.linalg.norm(b.reshape(b.shape[0], -1), dim=1)).tolist()
        result["col_norms_a"] = _subsample_1d(torch.linalg.norm(a.reshape(-1, a.shape[-1]), dim=0)).tolist()
        result["col_norms_b"] = _subsample_1d(torch.linalg.norm(b.reshape(-1, b.shape[-1]), dim=0)).tolist()

    return _sanitize(result)


def compute_quick_compare(tensor_a: torch.Tensor, tensor_b: torch.Tensor) -> dict:
    """Fast comparison: cosine similarity + max abs diff only (for overview)."""
    flat_a = tensor_a.float().reshape(-1)
    flat_b = tensor_b.float().reshape(-1)
    cos_sim = float(F.cosine_similarity(flat_a.unsqueeze(0), flat_b.unsqueeze(0)))
    max_diff = float((flat_a - flat_b).abs().max())
    return _sanitize({"cosine_similarity": cos_sim, "max_abs_diff": max_diff})


def _safe_quantiles(flat: torch.Tensor, n: int) -> list[float]:
    """Compute n evenly-spaced quantiles. Uses sorted subsample for large tensors."""
    numel = flat.numel()
    MAX_SORT = 10_000_000  # 10M elements max for sort
    if numel <= MAX_SORT:
        sorted_vals = flat.sort().values
    else:
        # Random subsample then sort
        indices = torch.randperm(numel)[:MAX_SORT]
        sorted_vals = flat[indices].sort().values
        numel = MAX_SORT
    # Pick n evenly spaced indices
    positions = torch.linspace(0, numel - 1, n + 1).long()
    return sorted_vals[positions].tolist()


def _dim_stats(t: torch.Tensor, dim: int) -> dict:
    """Compute per-row or per-col stats, subsampled for transport."""
    if dim == -1:
        means = t.mean(dim=-1).flatten()
        stds = t.std(dim=-1).flatten()
        norms = torch.linalg.norm(t.reshape(t.shape[0], -1), dim=-1)
    else:
        means = t.mean(dim=0).flatten()
        stds = t.std(dim=0).flatten()
        norms = torch.linalg.norm(t.reshape(-1, t.shape[-1]), dim=0)

    return {
        "means": _subsample_1d(means).tolist(),
        "stds": _subsample_1d(stds).tolist(),
        "norms": _subsample_1d(norms).tolist(),
        "count": int(means.numel()),
    }


def _subsample_1d(t: torch.Tensor) -> torch.Tensor:
    """Subsample a 1D tensor to at most MAX_LINE_POINTS."""
    n = t.numel()
    if n <= MAX_LINE_POINTS:
        return t
    stride = max(1, n // MAX_LINE_POINTS)
    return t[::stride]


def _subsample_2d(t: torch.Tensor) -> torch.Tensor:
    """Subsample a 2D tensor to at most MAX_HEATMAP_DIM x MAX_HEATMAP_DIM."""
    if t.ndim > 2:
        t = t.reshape(-1, t.shape[-1])
    rows, cols = t.shape
    row_stride = max(1, rows // MAX_HEATMAP_DIM)
    col_stride = max(1, cols // MAX_HEATMAP_DIM)
    return t[::row_stride, ::col_stride]
