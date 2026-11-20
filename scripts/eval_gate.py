"""Library gate on top of the cross-split ranker: strong library matches go to rank 1.

For each split, scores its S1/S2 candidate tables with the ranker trained on the other split,
applies casmi.fusion.library_gate over a grid of thresholds and writes results/gate_<tag>.csv.
The gated fraction per scenario shows how often a class-2 molecule would be wrongly gated.
"""

import argparse
import logging
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from train_ranker import MIX_S1, NAMES, load  # noqa: E402

from casmi.data import ROOT  # noqa: E402
from casmi.fusion import expected_ranks, library_gate, mrr_from_ranks  # noqa: E402
from casmi.splits import Split  # noqa: E402

log = logging.getLogger(__name__)
TAUS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 2.0)  # 2.0 = no gate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="fpmlp_v1")
    ap.add_argument("--tag", default="fp")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rows = []
    for test, train in (NAMES, NAMES[::-1]):
        booster = lgb.Booster(model_file=str(ROOT / "models" / f"ranker_{args.tag}_{train}.txt"))
        n = len(Split.load(ROOT / "data" / "splits" / f"{test}.npz").truth)
        for s in ("S1", "S2"):
            t = load(test, s, args.model)
            score = booster.predict(t[booster.feature_name()])
            mol, hit = t["molecule_id"].to_numpy(), t["hit"].to_numpy()
            for tau in TAUS:
                for top_only in (True, False):
                    g = library_gate(t, score, tau, top_only)
                    rows.append(dict(split=test, scenario=s, tau=tau, top_only=top_only,
                                     mrr=mrr_from_ranks(expected_ranks(mol, g, hit), n),
                                     gated=float((t["max_cos"] >= tau).groupby(mol).any().mean())))
    df = pd.DataFrame(rows)
    wide = df.pivot_table(index=["split", "tau", "top_only"], columns="scenario", values=["mrr", "gated"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide["mix"] = MIX_S1 * wide["mrr_S1"] + (1 - MIX_S1) * wide["mrr_S2"]
    wide = wide.reset_index()
    wide.to_csv(ROOT / "results" / f"gate_{args.tag}.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(wide.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
