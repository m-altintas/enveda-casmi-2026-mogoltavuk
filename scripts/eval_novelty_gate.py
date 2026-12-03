"""Novelty gate: predict, per molecule, whether the answer is among Engine 2's candidates (class-3 triage).

Label: the answer is in the molecule's candidate list. Under S2 (no library spectrum of the answer, pool
without train-only copies) it is absent for 25-34% of holdout/sim/lib6 molecules, the closest local proxy
for class 3 (not in PubChem). Features are molecule-level and known at test time: the out-of-fold
stage-1 score profile (top, gaps, entropy), candidate count, best library cosine, analog similarities and
precursor mass. Cross-fitted as in eval_isomer_stage2.py: train on half A (holdout + sim), test on half B
(lib6; np_examples has almost no absent answers and is reported for calibration only).
Prints ROC AUC and the absent-answer precision at fixed recall; writes results/novelty_<split>.parquet.
"""

import argparse
import logging
import pickle
import sys
import types

import numpy as np
import pandas as pd

from casmi.data import ROOT

sys.modules.setdefault("pv_fp", types.SimpleNamespace(molecule_logits=lambda *a, **k: None))
from eval_isomer_stage2 import HALF_A, HALF_B, load, stage1  # noqa: E402

from casmi.engine2.rows import PoolByKey  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
POOL_DIR = ROOT / "data" / "external" / "abo-v2-pool"


def channel_feats(splits: list[str]) -> pd.DataFrame:
    rows = []
    for name in splits:
        for s, scen in enumerate(("S1", "S2")):
            for r in pickle.load(open(RESULTS / f"e2ch_{name}_{scen}.pkl", "rb")):
                ana = sorted((sim for _, sim in r["anapol"]), reverse=True)
                rows.append({"group": f"{name}|{r['mid']}|{s}", "target": r["target"],
                             "n_spec": len(r["specs"]), "ana1": ana[0] if ana else 0.0,
                             "ana5": float(np.mean(ana[:5])) if ana else 0.0})
    return pd.DataFrame(rows).set_index("group")


def mol_feats(df: pd.DataFrame, ch: pd.DataFrame) -> pd.DataFrame:
    def per(g: pd.DataFrame) -> pd.Series:
        s = np.sort(g["s1"].to_numpy())[::-1]
        p = s / s.sum() if s.sum() > 0 else np.full(len(s), 1 / len(s))
        pad = np.pad(s, (0, max(0, 6 - len(s))))
        return pd.Series({"top": pad[0], "gap2": pad[0] - pad[1], "gap5": pad[0] - pad[4], "mean": s.mean(),
                          "entropy": float(-(p * np.log(p + 1e-12)).sum()), "n_cand": len(s),
                          "libmax": g["libmax"].iloc[0], "present": bool(g["y"].any()),
                          "split": g["split"].iloc[0], "S": g["S"].iloc[0]})
    m = df.groupby("group").apply(per)
    return m.join(ch)


FEATS = ["top", "gap2", "gap5", "mean", "entropy", "n_cand", "libmax", "target", "n_spec", "ana1", "ana5"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    P = PoolByKey(POOL_DIR)
    A, B = load(HALF_A, P), load(HALF_B, P)
    A["s1"], B["s1"] = stage1(B, A, a.seeds), stage1(A, B, a.seeds)
    MA, MB = mol_feats(A, channel_feats(HALF_A)), mol_feats(B, channel_feats(HALF_B))
    clf = HistGradientBoostingClassifier(max_depth=4, max_iter=300, learning_rate=0.05, random_state=0)
    clf.fit(MA[FEATS].astype(float), (~MA["present"].astype(bool)).astype(int))
    MB["p_absent"] = clf.predict_proba(MB[FEATS].astype(float))[:, 1]
    for name, sub in [("lib6", MB[MB["split"] != "np_examples"]), ("np_examples", MB[MB["split"] == "np_examples"])]:
        for s in (0, 1):
            part = sub[sub["S"] == s]
            absent = ~part["present"].astype(bool)
            auc = roc_auc_score(absent, part["p_absent"]) if 0 < absent.sum() < len(part) else float("nan")
            order = part.sort_values("p_absent", ascending=False)
            cum = (~order["present"].astype(bool)).cumsum().to_numpy()
            prec = {}
            for rec in (0.25, 0.5, 0.75):
                k = int(np.searchsorted(cum, rec * max(absent.sum(), 1))) + 1
                prec[rec] = round(cum[min(k, len(cum)) - 1] / k, 3)
            log.info("%s S%d: %d molecules, absent %.3f, mean p_absent %.3f, AUC %.3f, precision at recall %s",
                     name, s + 1, len(part), absent.mean(), part["p_absent"].mean(), auc, prec)
        sub.reset_index().to_parquet(RESULTS / f"novelty_{name}.parquet", index=False)


if __name__ == "__main__":
    main()
