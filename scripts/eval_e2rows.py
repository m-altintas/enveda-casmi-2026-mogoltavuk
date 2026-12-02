"""Local check of Engine 2 ranker training rows before an LB arm.

Fits the core's second ranker (engine.RANK settings, fewer seeds) on each sim_rank_rows_nofp.npz given and
scores held-out results/e2rows_<split>.npz rows (Xours, four blocks). Reports MRR@25 per scenario over all
molecules (an absent answer counts 0), so the numbers compare rankers on the same candidate lists.
megayak's rows may contain the evaluation structures: treat its score as an upper bound.

    python scripts/eval_e2rows.py --train ref/datasets/e2rows/sim_rank_rows_nofp.npz build/kaggle_e2rows_lib7/... \
        --eval holdout_2000_s0
"""

import argparse
import logging
import sys
import types
from pathlib import Path

import numpy as np

from casmi.data import ROOT

sys.modules.setdefault("pv_fp", types.SimpleNamespace(molecule_logits=lambda *a, **k: None))
from casmi.engine2 import engine as E  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
BASE_WIDTH = 31


def mrr(score: np.ndarray, y: np.ndarray, group: np.ndarray, topk: int = 25) -> float:
    rr = []
    for g in np.unique(group):
        m = group == g
        if not y[m].any():
            rr.append(0.0)
            continue
        rank = 1 + (score[m] > score[m][y[m]].max()).sum()
        rr.append(1.0 / rank if rank <= topk else 0.0)
    return float(np.mean(rr))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", nargs="+", type=Path, required=True)
    ap.add_argument("--eval", nargs="+", default=["holdout_2000_s0"])
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    evals = {}
    for name in a.eval:
        z = np.load(RESULTS / f"e2rows_{name}.npz", allow_pickle=True)
        X = np.delete(z["Xours"], range(BASE_WIDTH, BASE_WIDTH + 3), axis=1).astype(np.float32)
        evals[name] = (X, z["Y"].astype(bool), z["S"], z["mol"].astype(str))
    for path in a.train:
        t = np.load(path)
        models = [E._hgb(t["X"], t["Y"], np.where(t["S"] == 0, w, 1.0 - w), sd, E.RANK.GBM)
                  for w in E.RANK.W_A for sd in E.RANK.SEEDS[: a.seeds]]
        for name, (X, Y, S, mol) in evals.items():
            p = np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)
            res = {f"S{s + 1}": mrr(p[S == s], Y[S == s], mol[S == s]) for s in (0, 1)}
            log.info("%s -> %s: %s (%d train rows)", path.parent.name, name,
                     " ".join(f"{k} {v:.4f}" for k, v in res.items()), len(t["Y"]))


if __name__ == "__main__":
    main()
