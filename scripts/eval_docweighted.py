"""CV scores reweighted to the documentation profile of real class-2 answers.

For each ranker tag (and with/without the library gate), scores each split with the ranker
trained on the other split and reports S1, plain S2, and S2 weighted by casmi.docweight against
data/interim/doc_target.npz. Weighted S2 covers molecules whose answer is in the PubChem tier;
the rest behave like class 3 and are reported as the tier recall. Writes results/docweighted.csv.
"""

import logging
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from train_ranker import NAMES, load  # noqa: E402

from casmi.data import ROOT  # noqa: E402
from casmi.docweight import coverage, doc_weights  # noqa: E402
from casmi.fusion import expected_ranks, library_gate, mrr_from_ranks  # noqa: E402
from casmi.scoring import MAX_RANK  # noqa: E402
from casmi.splits import Split  # noqa: E402

log = logging.getLogger(__name__)
RUNS = (("nofp", None), ("npmass", None), ("fp", "fpmlp_v1"))
GATES = (2.0, 0.9)


def reciprocal(ranks: pd.Series) -> pd.Series:
    return pd.Series(np.where(ranks <= MAX_RANK, 1.0 / ranks, 0.0), index=ranks.index)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    target = np.load(ROOT / "data" / "interim" / "doc_target.npz")
    rows = []
    for test, train in (NAMES, NAMES[::-1]):
        n = len(Split.load(ROOT / "data" / "splits" / f"{test}.npz").truth)
        for tag, model in RUNS:
            booster = lgb.Booster(model_file=str(ROOT / "models" / f"ranker_{tag}_{train}.txt"))
            for s in ("S1", "S2"):
                t = load(test, s, model)
                base = booster.predict(t[booster.feature_name()])
                mol, hit = t["molecule_id"].to_numpy(), t["hit"].to_numpy()
                ans = t[t["hit"]].groupby("molecule_id")[["lsid", "lpmid"]].first()
                for tau in GATES:
                    ranks = expected_ranks(mol, library_gate(t, base, tau), hit)
                    row = dict(split=test, ranker=tag, gate=tau, scenario=s, mrr=mrr_from_ranks(ranks, n))
                    if s == "S2":
                        rr = reciprocal(ranks).reindex(ans.index).fillna(0.0)
                        pc = ans["lsid"].notna()
                        w = doc_weights(ans.loc[pc, "lsid"].to_numpy(), ans.loc[pc, "lpmid"].to_numpy(),
                                        target["lsid"], target["lpmid"])
                        row.update(mrr_in_tier=float(rr[pc].mean()), mrr_in_tier_w=float(np.average(rr[pc], weights=w)),
                                   tier_recall=float(pc.sum() / n), w_coverage=coverage(
                                       ans.loc[pc, "lsid"].to_numpy(), ans.loc[pc, "lpmid"].to_numpy(),
                                       target["lsid"], target["lpmid"]), ess=float(w.sum() ** 2 / (w ** 2).sum()))
                    rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "docweighted.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 100):
        print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
