"""Candidate features from the entropy search cache (scripts/build_entropy_cache.py).

Library features describe a candidate structure's own reference spectra in the mass window;
analog features describe how much a candidate resembles (Tanimoto) the structures of the
query's most similar spectra at any mass, weighted by spectral similarity to a power.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _with_keys(cache: pd.DataFrame, q_mol: pd.Series, ref_key: pd.Series) -> pd.DataFrame:
    return cache.assign(molecule_id=q_mol.reindex(cache["q_row"]).to_numpy(),
                        key=ref_key.reindex(cache["ref_row"]).to_numpy())


def library_features(cache: pd.DataFrame, q_mol: pd.Series, ref_key: pd.Series) -> pd.DataFrame:
    """Per (molecule_id, key): ent_max / ent_hyb (best open / hybrid similarity over the molecule's
    spectra and the structure's reference spectra) and ent_mean (per-spectrum best open, averaged
    over all of the molecule's spectra in `q_mol`, 0 for spectra without a match)."""
    c = _with_keys(cache, q_mol, ref_key)
    per_spec = c.groupby(["molecule_id", "key", "q_row"], as_index=False).agg(open=("open", "max"), hybrid=("hybrid", "max"))
    n_spec = q_mol.groupby(q_mol).size()
    f = per_spec.groupby(["molecule_id", "key"], as_index=False).agg(
        ent_max=("open", "max"), ent_hyb=("hybrid", "max"), ent_sum=("open", "sum"))
    f["ent_mean"] = f["ent_sum"] / f["molecule_id"].map(n_spec).to_numpy()
    return f.drop(columns="ent_sum").astype({c: np.float32 for c in ("ent_max", "ent_hyb", "ent_mean")})


def analog_lists(cache: pd.DataFrame, q_mol: pd.Series, ref_key: pd.Series, n: int, score: str = "hybrid") -> pd.DataFrame:
    """Per molecule, its n best analog structures by `score` (molecule_id, key, sim), best first."""
    c = _with_keys(cache, q_mol, ref_key)
    best = c.groupby(["molecule_id", "key"], as_index=False)[score].max().rename(columns={score: "sim"})
    best = best[best["sim"] > 0].sort_values(["molecule_id", "sim"], ascending=[True, False], kind="stable")
    return best.groupby("molecule_id", sort=False).head(n).reset_index(drop=True)


def weighted_tanimoto(cand_bits: np.ndarray, analog_bits: np.ndarray, sims: np.ndarray,
                      powers: tuple[int, ...] = (3, 6)) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Max Tanimoto of each candidate to any analog, and sim**p-weighted mean Tanimoto per power
    (NaN without analogs)."""
    if len(analog_bits) == 0:
        nan = np.full(len(cand_bits), np.nan, dtype=np.float32)
        return nan, {p: nan.copy() for p in powers}
    c, a = cand_bits.astype(np.float32), analog_bits.astype(np.float32)
    inter = c @ a.T
    union = c.sum(1)[:, None] + a.sum(1)[None, :] - inter
    tani = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
    out = {}
    for p in powers:
        w = np.asarray(sims, dtype=np.float32) ** p
        out[p] = (tani @ w / max(float(w.sum()), 1e-12)).astype(np.float32)
    return tani.max(1).astype(np.float32), out
