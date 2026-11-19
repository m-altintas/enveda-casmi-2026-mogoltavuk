"""Assemble the private Kaggle dataset: src/casmi, structures.parquet and the ranker model.

structures.parquet: normalized_smiles, ik14c, mass and the raw inchikey14 seen in train (used to
join library candidates to PubChem rows).
"""

import json
import shutil

import pandas as pd

from casmi.data import CANONICAL_KEYS, RAW_DIR, ROOT, STRUCTURE_MASS

OUT = ROOT / "build" / "kaggle_dataset"
SLUG = "maltintas/casmi-mogoltavuk-code"
RANKER = "nofp"


def main() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.copytree(ROOT / "src" / "casmi", OUT / "src" / "casmi", ignore=shutil.ignore_patterns("__pycache__"))
    keys = pd.read_parquet(CANONICAL_KEYS)
    mass = pd.read_parquet(STRUCTURE_MASS)
    raw = pd.read_parquet(RAW_DIR / "train.parquet", columns=["normalized_smiles", "inchikey14"]).drop_duplicates()
    raw = raw.drop_duplicates("normalized_smiles")
    s = keys.merge(mass, on="normalized_smiles", how="outer").merge(raw, on="normalized_smiles", how="left")
    s.to_parquet(OUT / "structures.parquet", index=False)
    shutil.copy(ROOT / "models" / f"ranker_{RANKER}_all.txt", OUT / "ranker.txt")
    meta = {"title": "casmi-mogoltavuk-code", "id": SLUG, "licenses": [{"name": "other"}]}
    (OUT / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
