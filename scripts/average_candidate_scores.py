"""Average the spectrum-model scores of several candidate files into one (a model ensemble).

Reads results/cands_<model>_<split>.parquet for each --models entry, averages `tani` and `emb`
per (molecule, ik14) and writes results/cands_<out>_<split>.parquet for the ranker CV.
"""

import argparse
import logging

import pandas as pd

from casmi.data import ROOT

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
KEYS = ["molecule", "ik14"]
SCORES = ["tani", "emb"]


def average(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Mean of SCORES over frames joined on KEYS; every frame must hold the same candidates."""
    base = frames[0][KEYS]
    for f in frames[1:]:
        if len(f) != len(base) or not f[KEYS].sort_values(KEYS).reset_index(drop=True).equals(
                base.sort_values(KEYS).reset_index(drop=True)):
            raise ValueError("candidate files do not hold the same (molecule, ik14) rows")
    stacked = pd.concat([f[KEYS + SCORES] for f in frames], ignore_index=True)
    return stacked.groupby(KEYS, as_index=False, sort=False)[SCORES].mean()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["np_examples", "holdout_2000_s0"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for split in args.splits:
        frames = [pd.read_parquet(RESULTS / f"cands_{m}_{split}.parquet") for m in args.models]
        out = average(frames)
        out.to_parquet(RESULTS / f"cands_{args.out}_{split}.parquet", index=False)
        log.info("%s: %d rows from %s", split, len(out), args.models)


if __name__ == "__main__":
    main()
