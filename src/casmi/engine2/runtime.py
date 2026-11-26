"""Engine 2 at inference time (Kaggle kernel), with the code the CV used.

Library = the competition's train.parquet (every row visible, keyed by metric key through
structures.parquet), pool = abo-v2-pool, channels from engine.compute_channels, FPNet molecule logits
from the kernel's FPNet bank. The two HGB bags are fitted here on the shipped CV rows (the engine also
fits its rankers at run time), and each molecule's candidates get the within-molecule rank blend.

`fuse` merges Engine 1's ranked table with Engine 2 by reciprocal rank on the metric key.
"""

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import engine as E
from . import pv
from .rows import BLOCKS, PoolByKey, frag_channels, fragment_masses, keyed, molecule_rows

log = logging.getLogger(__name__)
QUERY_COLS = ["molecule_id", "precursor_mz", "adduct", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities",
              "collision_energy_ev", "instrument_type"]
N_ANALOG = 200
PV_PRIORS, PV_SEEDS = (0.30, 0.60), (0, 1, 2, 3)
OURS_PRIORS, OURS_SEEDS = (0.35, 0.55), (0, 1)
W_PV = 0.88
E1_TOP = 50  # must equal cv_docweight.OOF_TOP (and fragments.FRAG_TOP): Engine 1 depth in the CV fusion
TIE = 1e-9  # fused-score tie-break toward Engine 1, also in scripts/fuse_engines.py


def fit_bag(X: np.ndarray, Y: np.ndarray, S: np.ndarray, priors, seeds, gbm) -> list:
    """HGB bag, sample weight w on S1 rows (S == 0) and 1 - w on S2 rows."""
    return [E._hgb(X, Y, np.where(S == 0, w, 1.0 - w), sd, gbm) for w in priors for sd in seeds]


def bag_score(models: list, X: np.ndarray) -> np.ndarray:
    return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)


def fit_rankers(train_rows: Path) -> tuple[list, list]:
    z = np.load(train_rows)
    start = time.time()
    pvm = fit_bag(z["Xpv"], z["Y"], z["S"], PV_PRIORS, PV_SEEDS, pv.CFG.GBM)
    ours = fit_bag(z["Xours"], z["Y"], z["S"], OURS_PRIORS, OURS_SEEDS, E.RANK.GBM)
    log.info("engine2 rankers: %d + %d HGBs on %d rows (%.0fs)", len(pvm), len(ours), len(z["Y"]), time.time() - start)
    return pvm, ours


def channels(test_path: Path, train_path: Path, row_keys: np.ndarray, P: PoolByKey) -> list:
    """Keyed channel records of every test molecule with candidates."""
    E.CFG.N_ANALOG = N_ANALOG
    start = time.time()
    L = E.load_library(str(train_path))
    if len(L["prec"]) != len(row_keys):
        raise ValueError(f"train.parquet has {len(L['prec'])} rows, the key list {len(row_keys)}")
    EP = P.engine_pool()
    E.POOL = EP
    L["row_p"] = EP["k2i"].reindex(row_keys).fillna(-1).to_numpy(dtype=np.int64)
    del L["ik"], L["smi"]
    index = E.build_index(L)
    te = pd.read_parquet(test_path, columns=QUERY_COLS)
    _, recs = E.compute_channels(L, index, ([], [], "cpu"), te)
    recs = [keyed(r, EP) for r in recs if len(r["cand"])]
    log.info("engine2 channels: %d molecules, %d spectra (%.0fs)", len(recs), len(te), time.time() - start)
    return recs


def score(recs: list, P: PoolByKey, zlog: dict, pvm: list, ours: list, workers: int) -> pd.DataFrame:
    """(molecule_id, key, smiles, e2) with e2 the within-molecule rank blend of the two bags."""
    start = time.time()
    fmap = fragment_masses({k for r in recs for k in r["cand_key"]}, P, workers)
    parts = []
    for r in recs:
        frag_channels(r, fmap)
        xpv, xours = molecule_rows(r, P, zlog.get(r["mid"]))
        blend = E.blend_scores({0: bag_score(pvm, xpv)}, {0: bag_score(ours, xours)}, W_PV)[0]
        keys = np.asarray(r["cand_key"])
        parts.append(pd.DataFrame({"molecule_id": r["mid"], "key": keys, "smiles": P.smiles[P.idx(keys)], "e2": blend}))
    log.info("engine2 scores: %d molecules (%.0fs)", len(parts), time.time() - start)
    return pd.concat(parts, ignore_index=True)


def rank_within(mol: np.ndarray, score: np.ndarray) -> np.ndarray:
    """1-based rank of each row inside its molecule by descending score (stable)."""
    return pd.Series(score).groupby(mol).rank(method="first", ascending=False).to_numpy().astype(np.int64)


def fuse(e1: pd.DataFrame, e2: pd.DataFrame, w: float, k: float, e1_top: int = E1_TOP) -> pd.DataFrame:
    """Reciprocal-rank fusion: e1 (molecule_id, key, smiles, score), e2 (molecule_id, key, smiles, e2).

    Each engine's best row per key counts; a key missing from one engine (or below Engine 1's top
    `e1_top`, the depth the CV dumps keep) gets 0 from it. Returns
    (molecule_id, key, smiles, fused), Engine 1's SMILES first.
    """
    a = e1.assign(r1=rank_within(e1["molecule_id"].to_numpy(), e1["score"].to_numpy()))
    a = a[a["r1"] <= e1_top].sort_values("r1").drop_duplicates(["molecule_id", "key"])
    a = a[["molecule_id", "key", "smiles", "r1"]]
    b = e2.assign(r2=rank_within(e2["molecule_id"].to_numpy(), e2["e2"].to_numpy()))
    b = b.sort_values("r2").drop_duplicates(["molecule_id", "key"])[["molecule_id", "key", "smiles", "r2"]]
    j = a.merge(b, on=["molecule_id", "key"], how="outer", suffixes=("", "_2"))
    j["smiles"] = j["smiles"].fillna(j.pop("smiles_2"))
    j["fused"] = (np.where(j["r1"].notna(), 1.0 / (k + j["r1"].fillna(0)), 0.0)
                  + w * np.where(j["r2"].notna(), 1.0 / (k + j["r2"].fillna(0)), 0.0)
                  + TIE * np.where(j["r1"].notna(), 1.0 / j["r1"].fillna(1), 0.0))  # ties go to Engine 1's order
    return j.drop(columns=["r1", "r2"])


__all__ = ["BLOCKS", "PoolByKey", "channels", "fit_rankers", "fuse", "score"]
