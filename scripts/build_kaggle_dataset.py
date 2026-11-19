"""Assemble the private Kaggle dataset: src/casmi plus structures.parquet."""

import json
import shutil

import pandas as pd

from casmi.data import CANONICAL_KEYS, ROOT, STRUCTURE_MASS

OUT = ROOT / "build" / "kaggle_dataset"
SLUG = "maltintas/casmi-mogoltavuk-code"


def main() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.copytree(ROOT / "src" / "casmi", OUT / "src" / "casmi", ignore=shutil.ignore_patterns("__pycache__"))
    keys = pd.read_parquet(CANONICAL_KEYS)
    mass = pd.read_parquet(STRUCTURE_MASS)
    keys.merge(mass, on="normalized_smiles", how="outer").to_parquet(OUT / "structures.parquet", index=False)
    meta = {"title": "casmi-mogoltavuk-code", "id": SLUG, "licenses": [{"name": "other"}]}
    (OUT / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
