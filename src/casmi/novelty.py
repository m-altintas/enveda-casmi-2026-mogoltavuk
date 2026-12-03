"""Novelty gate: probability that a molecule's answer is not among Engine 2's candidates (class-3 triage).

Molecule-level features known at test time: the stage-1 score profile over the molecule's candidates (the core's
second ranker, four blocks), the candidate count, the best library cosine, analog similarities, precursor mass
and the number of spectra. scripts/eval_novelty_gate.py builds the out-of-fold training table from our CV splits
(label: answer absent from the candidate list) and checks the gate (lib6 S2 ROC AUC 0.83); `run` refits it in a
Kaggle kernel from that table (no pickled model) and scores the test molecules with the shipped Engine 2 code.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

FEATS = ["top", "gap2", "gap5", "mean", "entropy", "n_cand", "libmax", "target", "n_spec", "ana1", "ana5"]
MASS_BLOCK = slice(31, 34)  # rows.BLOCKS puts the 3-column `mass` block after the 31 `base` columns
GATE = dict(max_depth=4, max_iter=300, learning_rate=0.05, random_state=0)


def score_profile(s1: np.ndarray) -> dict:
    """Stage-1 score profile of one molecule's candidates."""
    s = np.sort(np.asarray(s1, dtype=np.float64))[::-1]
    p = s / s.sum() if s.sum() > 0 else np.full(len(s), 1.0 / len(s))
    pad = np.pad(s, (0, max(0, 6 - len(s))))
    return {"top": pad[0], "gap2": pad[0] - pad[1], "gap5": pad[0] - pad[4], "mean": float(s.mean()),
            "entropy": float(-(p * np.log(p + 1e-12)).sum()), "n_cand": len(s)}


def channel_profile(rec: dict) -> dict:
    """Library and analog evidence of one keyed Engine 2 channel record."""
    ana = sorted((sim for _, sim in rec["anapol"]), reverse=True)
    lib = np.asarray(rec["lib"])
    return {"libmax": float(lib.max()) if len(lib) else 0.0, "target": rec["target"], "n_spec": len(rec["specs"]),
            "ana1": ana[0] if ana else 0.0, "ana5": float(np.mean(ana[:5])) if ana else 0.0}


def fit_gate(table: pd.DataFrame):
    from sklearn.ensemble import HistGradientBoostingClassifier

    y = (~table["present"].astype(bool)).astype(int)
    return HistGradientBoostingClassifier(**GATE).fit(table[FEATS].astype(float), y)


def run(test_path: Path, train_path: Path, row_keys: np.ndarray, pool_dir: Path, rows_npz: Path,
        table_path: Path, out_path: Path, workers: int = 4, seeds: int = 2) -> pd.DataFrame:
    """Score every test molecule; writes {molecule_id: p_absent} as JSON and returns the feature table."""
    from .engine2 import engine as E
    from .engine2.rows import PoolByKey, frag_channels, fragment_masses, molecule_rows
    from .engine2.runtime import channels

    start = time.time()
    P = PoolByKey(pool_dir)
    z = np.load(rows_npz)
    models = [E._hgb(z["X"], z["Y"], np.where(z["S"] == 0, w, 1.0 - w), sd, E.RANK.GBM)
              for w in E.RANK.W_A for sd in E.RANK.SEEDS[:seeds]]
    recs = channels(test_path, train_path, row_keys, P)
    fmap = fragment_masses({k for r in recs for k in r["cand_key"]}, P, workers)
    rows = []
    for r in recs:
        frag_channels(r, fmap)
        _, xours = molecule_rows(r, P, None)
        X = np.delete(xours, np.r_[MASS_BLOCK], axis=1)
        s1 = np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)
        rows.append({"molecule_id": r["mid"], **score_profile(s1), **channel_profile(r)})
    feats = pd.DataFrame(rows)
    gate = fit_gate(pd.read_parquet(table_path))
    feats["p_absent"] = gate.predict_proba(feats[FEATS].astype(float))[:, 1]
    out_path.write_text(json.dumps(dict(zip(feats["molecule_id"], feats["p_absent"].round(5)))))
    log.info("novelty gate: %d molecules, mean p_absent %.3f, >0.5: %d (%.0fs)", len(feats),
             feats["p_absent"].mean(), int((feats["p_absent"] > 0.5).sum()), time.time() - start)
    return feats
