"""Loading helpers for the competition parquet files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"
CANONICAL_KEYS = INTERIM_DIR / "canonical_ik14.parquet"
STRUCTURE_MASS = INTERIM_DIR / "structure_mass.parquet"
PEAKS_MZ = INTERIM_DIR / "peaks_mz.npy"
PEAKS_INT = INTERIM_DIR / "peaks_int.npy"
META_COLUMNS = [
    "inchikey14",
    "normalized_smiles",
    "ingest_lib",
    "adduct",
    "precursor_mz",
    "precursor_error_ppm",
    "num_peaks",
    "ionization_mode",
]


def load_train_meta(
    path: Path = RAW_DIR / "train.parquet",
    canonical_keys: Path = CANONICAL_KEYS,
) -> pd.DataFrame:
    """Train metadata without peak arrays, plus the metric key column `ik14c`.

    Index = positional row id in the parquet file. `ik14c` comes from
    scripts/build_canonical_keys.py and is null where RDKit cannot parse the SMILES.
    """
    if not canonical_keys.exists():
        raise FileNotFoundError(f"{canonical_keys} missing: run scripts/build_canonical_keys.py first")
    meta = pd.read_parquet(path, columns=META_COLUMNS)
    keys = pd.read_parquet(canonical_keys).set_index("normalized_smiles")["ik14c"]
    meta["ik14c"] = meta["normalized_smiles"].map(keys)
    for col in ("ingest_lib", "adduct", "ionization_mode"):
        meta[col] = meta[col].astype("category")
    return meta.reset_index(drop=True)
