"""Two spectrum models in one candidate score file: tani/emb from --a, tani2/emb2 from --b.

The ranker (casmi.ranker) uses tani2/emb2 as optional features, so the output works with every
script that takes a --model name (train_ranker.load). Writes results/cands_<out>_<split>.parquet.

Example (mfp fold-out scores for training rows, FPNet as the second model):
    python scripts/merge_cand_scores.py --a fpdual_mfpfo_e4 --b fpnetabo2 --out mfpfo_abo2 \
        --splits np_examples holdout_2000_s0 sim3000_s1_k0
"""

import argparse

import pandas as pd

from casmi.data import ROOT

RESULTS = ROOT / "results"
KEYS = ["molecule", "ik14"]


def merge(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    a = a[KEYS + ["tani", "emb"]].drop_duplicates(KEYS)
    b = b[KEYS + ["tani", "emb"]].drop_duplicates(KEYS).rename(columns={"tani": "tani2", "emb": "emb2"})
    out = a.merge(b, on=KEYS, how="outer", indicator=True)
    if (out["_merge"] != "both").any():
        raise ValueError(f"score files cover different candidates: {out['_merge'].value_counts().to_dict()}")
    return out.drop(columns="_merge")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", required=True)
    args = ap.parse_args()
    for name in args.splits:
        a = pd.read_parquet(RESULTS / f"cands_{args.a}_{name}.parquet")
        b = pd.read_parquet(RESULTS / f"cands_{args.b}_{name}.parquet")
        m = merge(a, b)
        m.to_parquet(RESULTS / f"cands_{args.out}_{name}.parquet", index=False)
        print(f"{name}: {len(m)} rows")


if __name__ == "__main__":
    main()
