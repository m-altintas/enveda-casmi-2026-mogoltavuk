"""Novelty gate: predict, per molecule, whether the answer is among Engine 2's candidates (class-3 triage).

Label: the answer is in the molecule's candidate list. Under S2 (no library spectrum of the answer, pool
without train-only copies) it is absent for 25-34% of holdout/sim/lib6 molecules, the closest local proxy
for class 3 (not in PubChem). Features are molecule-level and known at test time: the out-of-fold
stage-1 score profile (top, gaps, entropy), candidate count, best library cosine, analog similarities and
precursor mass. Cross-fitted as in eval_isomer_stage2.py: train on half A (holdout + sim), test on half B
(lib6; np_examples has almost no absent answers and is reported for calibration only).
Prints ROC AUC and the absent-answer precision at fixed recall; writes results/novelty_<split>.parquet and
results/novelty_train.parquet (both halves' out-of-fold features, the table casmi.novelty fits on in the kernel).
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
from casmi.novelty import FEATS, channel_profile, score_profile  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
POOL_DIR = ROOT / "data" / "external" / "abo-v2-pool"


def channel_feats(splits: list[str]) -> pd.DataFrame:
    rows = []
    for name in splits:
        for s, scen in enumerate(("S1", "S2")):
            for r in pickle.load(open(RESULTS / f"e2ch_{name}_{scen}.pkl", "rb")):
                prof = channel_profile(r)
                prof.pop("libmax")  # taken from the rows' libmax (same value) in mol_feats
                rows.append({"group": f"{name}|{r['mid']}|{s}", **prof})
    return pd.DataFrame(rows).set_index("group")


def mol_feats(df: pd.DataFrame, ch: pd.DataFrame) -> pd.DataFrame:
    def per(g: pd.DataFrame) -> pd.Series:
        return pd.Series({**score_profile(g["s1"].to_numpy()), "libmax": g["libmax"].iloc[0],
                          "present": bool(g["y"].any()), "split": g["split"].iloc[0], "S": g["S"].iloc[0]})
    return df.groupby("group").apply(per).join(ch)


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
    pd.concat([MA, MB]).reset_index().to_parquet(RESULTS / "novelty_train.parquet", index=False)  # kernel gate table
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
