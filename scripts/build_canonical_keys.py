"""Compute the leaderboard's canonical InChIKey14 for every unique train SMILES.

Writes data/interim/canonical_ik14.parquet with columns normalized_smiles, ik14c.
"""

from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from casmi.scoring import ik14_of

OUT = Path("data/interim/canonical_ik14.parquet")


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    smiles = pd.read_parquet("data/raw/train.parquet", columns=["normalized_smiles"])["normalized_smiles"].unique()
    print(f"{len(smiles):,} unique SMILES", flush=True)
    with Pool() as pool:
        keys = pool.map(ik14_of, smiles, chunksize=2000)
    out = pd.DataFrame({"normalized_smiles": smiles, "ik14c": keys})
    print("unparseable:", out["ik14c"].isna().sum(), flush=True)
    out.to_parquet(OUT, index=False)


if __name__ == "__main__":
    main()
