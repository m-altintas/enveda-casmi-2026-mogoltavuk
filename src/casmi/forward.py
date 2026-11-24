"""Compare forward-model (e.g. ICEBERG) predicted spectra with measured ones.

Pure numpy, so it runs in both the main env and the forward-model env.
"""

from __future__ import annotations

import numpy as np

PPM = 20.0
MIN_DA = 0.005


def merge_peaks(spec: np.ndarray, min_rel: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Collapse predicted (m/z, intensity) rows: drop rows below `min_rel` of the base peak and
    sum rows with the same m/z (rounded to 1e-4)."""
    spec = np.asarray(spec, dtype=float).reshape(-1, 2)
    mz, it = spec[:, 0], spec[:, 1]
    keep = it > min_rel * max(it.max(initial=0.0), 1e-12)
    mz, it = np.round(mz[keep], 4), it[keep]
    u, inv = np.unique(mz, return_inverse=True)
    return u, np.bincount(inv, weights=it, minlength=len(u))


def tolerance_cosine(qmz: np.ndarray, qit: np.ndarray, pmz: np.ndarray, pit: np.ndarray,
                     ppm: float = PPM, min_da: float = MIN_DA) -> float:
    """Cosine between a measured (q) and a predicted (p) spectrum.

    Each predicted peak goes to the nearest measured peak within max(ppm, min_da); unmatched
    predicted intensity only enters the norm. NaN if either spectrum is empty."""
    qmz, qit, pmz, pit = (np.asarray(a, dtype=float) for a in (qmz, qit, pmz, pit))
    if len(qmz) == 0 or len(pmz) == 0:
        return float("nan")
    order = np.argsort(qmz)
    qmz, qit = qmz[order], qit[order]
    if len(qmz) == 1:
        idx = np.zeros(len(pmz), dtype=int)
    else:
        right = np.clip(np.searchsorted(qmz, pmz), 1, len(qmz) - 1)
        left = right - 1
        idx = np.where(np.abs(qmz[left] - pmz) <= np.abs(qmz[right] - pmz), left, right)
    tol = np.maximum(qmz[idx] * ppm * 1e-6, min_da)
    hit = np.abs(qmz[idx] - pmz) <= tol
    matched = np.bincount(idx[hit], weights=pit[hit], minlength=len(qmz))
    denom = np.linalg.norm(qit) * np.linalg.norm(pit)
    return float(matched @ qit / denom) if denom > 0 else float("nan")


def formula_reorder(molecule_id: np.ndarray, score: np.ndarray, formula: np.ndarray, feat: np.ndarray,
                    weight: float, top: int) -> np.ndarray:
    """Reorder each molecule's top rows within formula groups by z(score) + weight * z(feat).

    z-scores are taken over the molecule's top rows; a missing feat counts as the mean (z = 0).
    Each formula group keeps the score values (slots) it had, so only rows of the same formula
    trade places. Rows outside the top are unchanged.
    """
    import pandas as pd

    score = np.asarray(score, dtype=np.float64)
    s = pd.Series(score)
    mask = (s.groupby(np.asarray(molecule_id)).rank(ascending=False, method="first") <= top).to_numpy()
    d = pd.DataFrame({"m": np.asarray(molecule_id)[mask], "f": np.asarray(formula)[mask],
                      "s": score[mask], "x": np.asarray(feat, np.float64)[mask]}, index=np.flatnonzero(mask))

    def z(col: str) -> pd.Series:
        g = d.groupby("m")[col]
        return ((d[col] - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0.0)

    d["key"] = z("s") + weight * z("x")
    out = score.copy()
    for _, g in d.groupby(["m", "f"], sort=False):
        if len(g) > 1:
            out[g.sort_values("key", ascending=False, kind="stable").index] = np.sort(g["s"].to_numpy())[::-1]
    return out
