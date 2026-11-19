"""Exact monoisotopic mass of every unique train SMILES -> data/interim/structure_mass.parquet."""

from multiprocessing import Pool

import pandas as pd

from casmi.chem import exact_mass
from casmi.data import RAW_DIR, STRUCTURE_MASS


def main() -> None:
    smiles = pd.read_parquet(RAW_DIR / "train.parquet", columns=["normalized_smiles"])["normalized_smiles"].unique()
    with Pool() as pool:
        masses = pool.map(exact_mass, smiles, chunksize=5000)
    STRUCTURE_MASS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"normalized_smiles": smiles, "mass": masses}).to_parquet(STRUCTURE_MASS, index=False)


if __name__ == "__main__":
    main()
