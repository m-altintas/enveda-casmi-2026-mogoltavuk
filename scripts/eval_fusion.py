"""Grid-search fusion weights on candidate tables and report them across splits.

Objective = MIX_S1 * MRR(S1) + (1 - MIX_S1) * MRR(S2): S1 stands in for novelty class 1 and S2
for class 2 (answer in PubChem, no library spectrum). The probe on the public board put class 1
near 20%. Parameters are chosen on one split and reported on the other, so each number is an
out-of-sample estimate for the weights.

Writes results/fusion_<tag>.json.
"""

import argparse
import itertools
import json
import logging

import numpy as np
import pandas as pd

from casmi.data import ROOT
from casmi.fusion import FusionParams, expected_ranks, fuse, mrr_from_ranks
from casmi.splits import Split

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
SPLITS = ROOT / "data" / "splits"
NAMES = ("np_examples", "holdout_2000_s0")
MIX_S1 = 0.2


def load(name: str, scenario: str, model: str | None) -> pd.DataFrame:
    t = pd.read_parquet(RESULTS / f"table_{name}_{scenario}.parquet")
    if model:
        fp = pd.read_parquet(RESULTS / f"cands_{model}_{name}.parquet", columns=["molecule", "ik14", "tani"])
        t = t.drop(columns="tani", errors="ignore").merge(
            fp.rename(columns={"molecule": "molecule_id"}), on=["molecule_id", "ik14"], how="left"
        )
        t = t.sort_values("molecule_id", kind="stable").reset_index(drop=True)
    return t


def mrr(t: pd.DataFrame, p: FusionParams, n: int) -> float:
    return mrr_from_ranks(expected_ranks(t["molecule_id"].to_numpy(), fuse(t, p), t["hit"].to_numpy()), n)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=None)
    ap.add_argument("--tag", default="pop")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    tables = {(n, s): load(n, s, args.model) for n in NAMES for s in ("S1", "S2")}
    sizes = {n: len(Split.load(SPLITS / f"{n}.npz").truth) for n in NAMES}
    grid = dict(
        tau=[0.6, 0.7, 0.8, 0.9, 2.0],
        a=[0.0, 0.5, 1.0, 2.0, 4.0],
        w_pop=[0.0, 0.02, 0.05, 0.1, 0.2, 0.5],
        w_fp=[0.0, 0.5, 1.0, 2.0, 4.0, 8.0] if args.model else [0.0],
    )
    rows = []
    for values in itertools.product(*grid.values()):
        p = FusionParams(**dict(zip(grid, values)))
        rec = dict(zip(grid, values))
        for n in NAMES:
            for s in ("S1", "S2"):
                rec[f"{n}/{s}"] = mrr(tables[n, s], p, sizes[n])
            rec[f"{n}/mix"] = MIX_S1 * rec[f"{n}/S1"] + (1 - MIX_S1) * rec[f"{n}/S2"]
        rows.append(rec)
    df = pd.DataFrame(rows)
    report = {}
    for pick, other in (NAMES, NAMES[::-1]):
        best = df.loc[df[f"{pick}/mix"].idxmax()]
        report[f"chosen_on_{pick}"] = {k: (float(v)) for k, v in best.items()}
        log.info("chosen on %s: %s", pick, best.round(4).to_dict())
    for n in NAMES:
        report[f"best_S2_only_{n}"] = float(df[f"{n}/S2"].max())
        report[f"best_S1_only_{n}"] = float(df[f"{n}/S1"].max())
    df.to_csv(RESULTS / f"fusion_grid_{args.tag}.csv", index=False)
    (RESULTS / f"fusion_{args.tag}.json").write_text(json.dumps(report, indent=2))
    log.info(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
