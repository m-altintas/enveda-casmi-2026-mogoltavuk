"""Features of the learned isomer-group ranker (D3), shared by training and the Kaggle cell.

One group = the members of the leader's formula group inside the top 25 of a final list, in list order. Inputs
are only what the ICE/GL cell already has: each member's 1-based list position and its ICEBERG / GLACIER
`ex_mean` scores (None = not covered). Pure numpy so the kernel can import it without the training stack.
"""

import math

import numpy as np

FM_NAMES = ("ice", "gl")
FEATURES = ["pos", "crank", "size", "pos_rel", "inv_pos_z"] + [
    f"{m}_{k}" for m in FM_NAMES for k in ("cov", "has", "f", "z", "rk", "gapmax", "vs_lead")]


def _z(x: np.ndarray) -> np.ndarray:
    sd = x.std(ddof=1) if len(x) > 1 else 0.0
    return (x - x.mean()) / sd if sd > 1e-12 else np.zeros_like(x)


def _clean(v) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return math.nan
    return f if math.isfinite(f) else math.nan


def group_features(pos: list[int], scores: dict[str, list]) -> np.ndarray:
    """Feature matrix (members x FEATURES) for one group. `pos` ascending 1-based list positions; `scores` maps
    each name in FM_NAMES to the members' scores (None / NaN = not covered)."""
    pos_a = np.asarray(pos, dtype=np.float64)
    n = len(pos_a)
    cols = [pos_a, np.arange(1, n + 1, dtype=np.float64), np.full(n, float(n)), pos_a - pos_a.min(),
            _z(1.0 / pos_a)]
    for name in FM_NAMES:
        raw = np.array([_clean(v) for v in scores.get(name, [None] * n)], dtype=np.float64)
        cov = ~np.isnan(raw)
        filled = np.where(cov, raw, np.nanmin(raw) if cov.any() else 0.0)
        z = _z(filled)
        rk = (-filled).argsort(kind="stable").argsort(kind="stable") + 1.0
        cols += [cov.astype(np.float64), np.full(n, cov.mean()), filled, z, rk, filled.max() - filled, z - z[0]]
    return np.column_stack(cols).astype(np.float32)


def fixed_fusion(pos: list[int], scores: dict[str, list], lam: float = 0.5, min_covered: int = 2) -> np.ndarray:
    """The frozen cell's rerank_multi value for one group (higher = better): z(1/pos) + lam * z(score) per
    re-scorer covering >= 2 members, z over covered members, uncovered -> 0."""
    pos_a = np.asarray(pos, dtype=np.float64)
    fused = _z(1.0 / pos_a)
    n_cov = [int((~np.isnan(np.array([_clean(v) for v in scores[m]]))).sum()) for m in FM_NAMES]
    if not any(c >= max(2, min_covered) for c in n_cov):
        return fused
    for name, c in zip(FM_NAMES, n_cov):
        if c < 2:
            continue
        raw = np.array([_clean(v) for v in scores[name]])
        cov = ~np.isnan(raw)
        zc = np.zeros(len(raw))
        zc[cov] = _z(raw[cov])
        fused = fused + lam * zc
    return fused
