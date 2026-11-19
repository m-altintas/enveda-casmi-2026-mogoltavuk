"""Learned candidate ranker (LightGBM LambdaRank) over per-candidate evidence.

Features are absolute (cosine, documentation, fingerprint similarity) and relative to the
molecule's other candidates (gap to the best, rank within the molecule), so the model can learn
when a library match is trustworthy and when documentation should win.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BASE = ("cos", "lsid", "lpmid", "pop", "tani")
FEATURES = (
    "cos", "has_lib", "lsid", "lpmid", "pop", "tani",
    "cos_gap", "pop_gap", "tani_gap", "cos_rank", "pop_rank", "tani_rank",
    "n_cands", "n_lib", "max_cos",
)


def add_features(t: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of candidate table `t` with FEATURES; rows of a molecule stay together."""
    t = t.copy()
    if "tani" not in t:
        t["tani"] = np.nan
    t["has_lib"] = t["cos"].notna().astype(np.float32)
    g = t.groupby("molecule_id", sort=False)
    for col in ("cos", "pop", "tani"):
        filled = t[col].fillna(-1.0)
        t[f"{col}_gap"] = filled - filled.groupby(t["molecule_id"]).transform("max")
        t[f"{col}_rank"] = filled.groupby(t["molecule_id"]).rank(ascending=False, method="average")
    t["n_cands"] = g["pop"].transform("size").astype(np.float32)
    t["n_lib"] = g["has_lib"].transform("sum")
    t["max_cos"] = t["cos"].fillna(-1.0).groupby(t["molecule_id"]).transform("max")
    return t


def subsample(t: pd.DataFrame, top: int = 200, n_random: int = 200, seed: int = 0) -> pd.DataFrame:
    """Training rows: answers, library candidates, the top `top` by documentation and by
    fingerprint similarity, and `n_random` random others per molecule (needs add_features
    columns). The random rows matter: without them the model never sees the long tail of
    poorly documented candidates and may score it arbitrarily high at inference."""
    keep = t["hit"] | (t["has_lib"] > 0) | (t["pop_rank"] <= top) | (t["tani_rank"] <= top)
    rng = np.random.default_rng(seed)
    order = pd.Series(rng.random(len(t)), index=t.index).groupby(t["molecule_id"]).rank(method="first")
    return t.loc[keep | (order <= n_random)]
