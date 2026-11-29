"""Learned candidate ranker (LightGBM LambdaRank) over per-candidate evidence.

Features are absolute (cosine, documentation, fingerprint similarity) and relative to the
molecule's other candidates (gap to the best, rank within the molecule), so the model can learn
when a library match is trustworthy and when documentation should win.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BASE = ("cos", "lsid", "lpmid", "pop", "tani", "emb")
SPECTRAL_MODEL = ("tani", "emb", "tani2", "emb2", "dfp")  # spectrum-model scores (2: an optional second model; dfp: DreaMS
# embedding -> fingerprint); absent when not run
ANALOG = ("ana_max", "ana_w", "ana_cos")  # analog support (casmi.analogs); absent when not computed
DANALOG = ("dana_max", "dana_w", "dana_cos")  # analog support by DreaMS embedding cosine; absent when not computed
ENTROPY = ("ent_max", "ent_hyb", "ent_mean", "eana_max", "eana_w3", "eana_w6", "eana_best")  # casmi.entropy_features
FEATURES = (
    "cos", "has_lib", "lsid", "lpmid", "pop", "tani", "emb",
    "cos_gap", "pop_gap", "tani_gap", "emb_gap", "cos_rank", "pop_rank", "tani_rank", "emb_rank",
    "n_cands", "n_lib", "max_cos",
    "abs_mass_err", "np_coconut", "np_lotus", "np_npatlas",
    "ana_max", "ana_w", "ana_cos", "ana_max_gap", "ana_w_gap", "ana_w_rank",
    "tani2", "emb2", "tani2_gap", "emb2_gap", "tani2_rank", "emb2_rank",
    *ENTROPY, "ent_max_gap", "ent_hyb_gap", "ent_max_rank", "eana_w3_gap", "eana_w3_rank",
    *DANALOG, "dana_max_gap", "dana_w_gap", "dana_w_rank",
    "dfp", "dfp_gap", "dfp_rank",
)


def select_features(t: pd.DataFrame) -> list[str]:
    """FEATURES without the spectrum-model and analog scores that `t` does not have (all NaN)."""
    missing = {c for c in SPECTRAL_MODEL if c not in t or t[c].isna().all()}
    no_analogs = all(c not in t or t[c].isna().all() for c in ANALOG)
    no_entropy = all(c not in t or t[c].isna().all() for c in ENTROPY)
    no_danalogs = all(c not in t or t[c].isna().all() for c in DANALOG)
    return [f for f in FEATURES if f.split("_")[0] not in missing and not (no_analogs and f.startswith("ana_"))
            and not (no_entropy and f.startswith(("ent_", "eana_"))) and not (no_danalogs and f.startswith("dana_"))]


def add_features(t: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of candidate table `t` with FEATURES; rows of a molecule stay together."""
    t = t.copy()
    for col in SPECTRAL_MODEL + ANALOG + ENTROPY + DANALOG:
        if col not in t:
            t[col] = np.nan
    t["has_lib"] = t["cos"].notna().astype(np.float32)
    g = t.groupby("molecule_id", sort=False)
    for col in ("cos", "pop", "tani", "emb", "ana_max", "ana_w", "tani2", "emb2", "ent_max", "ent_hyb", "eana_w3", "dana_max", "dana_w", "dfp"):
        filled = t[col].fillna(-1.0)
        t[f"{col}_gap"] = filled - filled.groupby(t["molecule_id"]).transform("max")
        t[f"{col}_rank"] = filled.groupby(t["molecule_id"]).rank(ascending=False, method="average")
    t["n_cands"] = g["pop"].transform("size").astype(np.float32)
    t["n_lib"] = g["has_lib"].transform("sum")
    t["max_cos"] = t["cos"].fillna(-1.0).groupby(t["molecule_id"]).transform("max")
    t["abs_mass_err"] = t["mass_err_ppm"].abs() if "mass_err_ppm" in t else np.nan
    bits = t["np"].where(t["np"] >= 0) if "np" in t else pd.Series(np.nan, index=t.index)
    for flag, name in ((1, "np_coconut"), (2, "np_lotus"), (4, "np_npatlas")):
        t[name] = np.where(bits.isna(), np.nan, (bits.fillna(0).astype(int) & flag) > 0)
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
