"""Candidate features from the entropy search cache (scripts/build_entropy_cache.py).

Library features describe a candidate structure's own reference spectra in the mass window;
analog features describe how much a candidate resembles (Tanimoto) the structures of the
query's most similar spectra at any mass, weighted by spectral similarity to a power.
"""

from __future__ import annotations

from collections.abc import Callable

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


LIB_COLS = ("ent_max", "ent_hyb", "ent_mean")
ANA_COLS = ("eana_max", "eana_w3", "eana_w6", "eana_best")


def candidate_features(mol: np.ndarray, ik14: np.ndarray, cand_packed: np.ndarray, win: pd.DataFrame,
                       analog_rows: pd.DataFrame, q_mol: pd.Series, ref_key: pd.Series, raw_key: pd.Series,
                       fp_keys: pd.Index, analog_packed: Callable[[np.ndarray], np.ndarray],
                       n_analogs: int, n_bits: int) -> pd.DataFrame:
    """LIB_COLS + ANA_COLS for candidate rows (mol, ik14, cand_packed aligned), shared by CV and Kaggle.

    win / analog_rows: search records (casmi.entropy.search_records) the scenario allows; q_mol maps a
    query row to its molecule, ref_key a reference row to its metric key, raw_key a metric key to the
    raw InChIKey14 candidates use. Analogs come from analog_rows ∪ win (the window holds the query's
    own structure, which a test-time search also sees), restricted to keys in fp_keys;
    analog_packed(keys) returns their packed fingerprints."""
    lib = library_features(win, q_mol, ref_key)
    lib["ik14"] = lib["key"].map(raw_key).fillna(lib["key"])
    lib = lib.groupby(["molecule_id", "ik14"], as_index=False)[list(LIB_COLS)].max()
    out = pd.DataFrame({"molecule_id": mol, "ik14": ik14}).merge(lib, on=["molecule_id", "ik14"], how="left")
    pool = pd.concat([analog_rows, win]).drop_duplicates(["q_row", "ref_row"])
    ana = analog_lists(pool, q_mol, ref_key.where(ref_key.isin(fp_keys)), n_analogs)
    for c in ANA_COLS:
        out[c] = np.float32(np.nan)
    by_mol = {m: g for m, g in ana.groupby("molecule_id", sort=False)}
    for m, idx in out.groupby("molecule_id", sort=False).indices.items():
        g = by_mol.get(m)
        if g is None:
            continue
        cbits = np.unpackbits(cand_packed[idx], axis=1)[:, :n_bits]
        abits = np.unpackbits(np.asarray(analog_packed(g["key"].to_numpy())), axis=1)[:, :n_bits]
        mx, w = weighted_tanimoto(cbits, abits, g["sim"].to_numpy(), powers=(3, 6))
        pos = out.columns.get_indexer(list(ANA_COLS))
        out.iloc[idx, pos] = np.column_stack([mx, w[3], w[6], np.full(len(idx), g["sim"].max(), np.float32)])
    return out[list(LIB_COLS + ANA_COLS)].astype(np.float32)
