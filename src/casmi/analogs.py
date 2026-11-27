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

from casmi.peaks import binned_matrix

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


def _unit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """float32 L2-normalised rows (non-finite rows zeroed) and the mask of finite rows."""
    x = np.asarray(x, dtype=np.float32)
    ok = np.isfinite(x).all(1)
    x = np.where(ok[:, None], x, 0.0)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12), ok


def dense_top(q: np.ndarray, ref: np.ndarray, k: int, chunk: int = 200_000, q_chunk: int = 1_000):
    """top_analogs for dense embeddings (cosine; rows need not be normalised). Non-finite rows,
    e.g. DreaMS embeddings of spectra without peaks, never match. `ref` may be a memmap."""
    qn, q_ok = _unit(q)
    best_idx, best_cos = empty_top(len(qn), k)
    for s in range(0, len(ref), chunk):
        r, r_ok = _unit(ref[s:s + chunk])
        kk = min(k, len(r))
        for a in range(0, len(qn), q_chunk):
            sims = qn[a:a + q_chunk] @ r.T
            sims[:, ~r_ok] = -1.0
            part = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
            best_idx[a:a + q_chunk], best_cos[a:a + q_chunk] = merge_top(
                best_idx[a:a + q_chunk], best_cos[a:a + q_chunk], part + s, np.take_along_axis(sims, part, 1), k)
    best_idx[~q_ok], best_cos[~q_ok] = -1, 0.0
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


def search(q_mz: np.ndarray, q_int: np.ndarray, ref_mz: np.ndarray, ref_int: np.ndarray, k: int,
           ref_chunk: int = 100_000, q_chunk: int = 1_000):
    """Top-k reference positions and cosines for each query spectrum (top-k peak arrays)."""
    q = binned_matrix(np.asarray(q_mz), np.asarray(q_int, dtype=np.float32))
    best_idx, best_cos = empty_top(q.shape[0], k)
    for s in range(0, len(ref_mz), ref_chunk):
        ref = binned_matrix(np.asarray(ref_mz[s:s + ref_chunk]), np.asarray(ref_int[s:s + ref_chunk], dtype=np.float32))
        for a in range(0, q.shape[0], q_chunk):
            idx, cos = top_analogs(q[a:a + q_chunk], ref, k, chunk=ref_chunk, offset=s)
            best_idx[a:a + q_chunk], best_cos[a:a + q_chunk] = merge_top(
                best_idx[a:a + q_chunk], best_cos[a:a + q_chunk], idx, cos, k)
    return best_idx, best_cos


def analog_table(q_mol, q_mode, q_mz, q_int, ref_key, ref_mode, ref_mz, ref_int, k: int, n: int) -> pd.DataFrame:
    """Per molecule, its n best analog structures over all its spectra, searched within each
    ionization mode (molecule_id, key, cos). Reference rows must have a structure key."""
    q_mol, q_mode, ref_key, ref_mode = map(np.asarray, (q_mol, q_mode, ref_key, ref_mode))
    frames = []
    for m in np.unique(q_mode):
        qs, rs = np.flatnonzero(q_mode == m), np.flatnonzero(ref_mode == m)
        if len(rs) == 0:
            continue
        idx, cos = search(q_mz[qs], q_int[qs], ref_mz[rs], ref_int[rs], k)
        frames.append(molecule_analogs(q_mol[qs], idx, cos, ref_key[rs], n))
    if not frames:
        return pd.DataFrame({"molecule_id": [], "key": [], "cos": []})
    ana = pd.concat(frames).groupby(["molecule_id", "key"], as_index=False)["cos"].max()
    ana = ana.sort_values(["molecule_id", "cos"], ascending=[True, False], kind="stable")
    return ana.groupby("molecule_id", sort=False).head(n).reset_index(drop=True)


def candidate_features(mol: np.ndarray, cand_packed: np.ndarray, ana: pd.DataFrame,
                       analog_packed: dict, n_bits: int) -> pd.DataFrame:
    """ana_max, ana_w (per candidate) and ana_cos (per molecule) for candidate rows in `mol`
    order; `analog_packed` maps an analog key to its packed fingerprint (unknown keys skipped)."""
    mol = np.asarray(mol)
    out = {c: np.full(len(mol), np.nan, dtype=np.float32) for c in ("ana_max", "ana_w", "ana_cos")}
    by_mol = {m: g for m, g in ana.groupby("molecule_id", sort=False)}
    for m, idx in pd.Series(np.arange(len(mol))).groupby(mol, sort=False).indices.items():
        g = by_mol.get(m)
        if g is None:
            continue
        g = g[g["key"].isin(analog_packed.keys())]
        if g.empty:
            continue
        abits = np.unpackbits(np.stack([analog_packed[key] for key in g["key"]]), axis=1)[:, :n_bits]
        cbits = np.unpackbits(cand_packed[idx], axis=1)[:, :n_bits]
        out["ana_max"][idx], out["ana_w"][idx] = analog_scores(cbits, abits, g["cos"].to_numpy())
        out["ana_cos"][idx] = float(g["cos"].max())
    return pd.DataFrame(out)
