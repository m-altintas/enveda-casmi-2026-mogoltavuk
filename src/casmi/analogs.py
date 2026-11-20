"""Analog support: candidates that resemble the structures of a query's spectral analogs.

A query's closest library spectra at any mass usually belong to related structures (same
scaffold, a different substituent). A candidate that shares substructure with those analog
structures is more plausible than one that does not, even when no candidate has a spectrum of
its own (class 2). Analogs are found by binned cosine over the whole reference library; the
reference set must follow the CV scenario so that the answer's own spectra are never used where
the scenario withholds them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

WEIGHT_POWER = 4  # analog weight = cosine ** WEIGHT_POWER


def merge_top(best_idx: np.ndarray, best_cos: np.ndarray, new_idx: np.ndarray, new_cos: np.ndarray, k: int):
    """Keep the k highest-cosine (index, cosine) pairs per row from two candidate sets."""
    cand_idx = np.concatenate([best_idx, new_idx], axis=1)
    cand_cos = np.where(cand_idx >= 0, np.concatenate([best_cos, new_cos], axis=1), -1.0)
    order = np.argsort(-cand_cos, axis=1, kind="stable")[:, :k]
    idx = np.take_along_axis(cand_idx, order, 1)
    cos = np.maximum(np.take_along_axis(cand_cos, order, 1), 0.0).astype(np.float32)
    idx[cos <= 0] = -1
    return idx, cos


def empty_top(n: int, k: int):
    return np.full((n, k), -1, dtype=np.int64), np.zeros((n, k), dtype=np.float32)


def top_analogs(q: sparse.csr_matrix, ref: sparse.csr_matrix, k: int, chunk: int = 200_000, offset: int = 0):
    """Indices (+ offset) and cosines of the k most similar reference rows per query row (best
    first); -1 / 0 pad rows with fewer than k references. Rows must be L2-normalised."""
    best_idx, best_cos = empty_top(q.shape[0], k)
    for s in range(0, ref.shape[0], chunk):
        sims = np.asarray((q @ ref[s:s + chunk].T).todense(), dtype=np.float32)
        kk = min(k, sims.shape[1])
        part = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
        best_idx, best_cos = merge_top(best_idx, best_cos, part + s + offset, np.take_along_axis(sims, part, 1), k)
    return best_idx, best_cos


def molecule_analogs(mol: np.ndarray, idx: np.ndarray, cos: np.ndarray, ref_key: np.ndarray, n: int) -> pd.DataFrame:
    """Per molecule, its n best analog structures (molecule_id, key, cos = best over spectra)."""
    valid = idx >= 0
    rows = pd.DataFrame({
        "molecule_id": np.repeat(np.asarray(mol), idx.shape[1])[valid.ravel()],
        "key": ref_key[idx[valid]],
        "cos": cos[valid],
    })
    best = rows.groupby(["molecule_id", "key"], as_index=False)["cos"].max()
    best = best.sort_values(["molecule_id", "cos"], ascending=[True, False], kind="stable")
    return best.groupby("molecule_id", sort=False).head(n).reset_index(drop=True)


def analog_scores(cand_bits: np.ndarray, analog_bits: np.ndarray, analog_cos: np.ndarray):
    """Max Tanimoto to any analog, and the cos**WEIGHT_POWER weighted mean Tanimoto (NaN without analogs)."""
    if len(analog_bits) == 0:
        nan = np.full(len(cand_bits), np.nan, dtype=np.float32)
        return nan, nan.copy()
    c = cand_bits.astype(np.float32)
    a = analog_bits.astype(np.float32)
    inter = c @ a.T
    union = c.sum(1)[:, None] + a.sum(1)[None, :] - inter
    tani = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
    w = np.asarray(analog_cos, dtype=np.float32) ** WEIGHT_POWER
    weighted = tani @ w / max(float(w.sum()), 1e-9)
    return tani.max(1).astype(np.float32), weighted.astype(np.float32)
