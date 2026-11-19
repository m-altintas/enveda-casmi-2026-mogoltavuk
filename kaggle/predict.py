"""Kaggle inference: spectral library search over the full train library.

Runs offline. Inputs: the competition data and the private dataset holding `src/casmi` and
`structures.parquet` (normalized_smiles, ik14c, mass). Locally, set CASMI_COMP_DIR,
CASMI_CODE_DIR and CASMI_OUT to run the same code.
"""

import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _find_dir(env: str, marker: str) -> Path:
    if os.environ.get(env):
        return Path(os.environ[env])
    hits = sorted(Path("/kaggle/input").rglob(marker))
    if not hits:
        raise FileNotFoundError(f"No {marker} under /kaggle/input")
    return hits[0].parent


COMP = _find_dir("CASMI_COMP_DIR", "test.parquet")
CODE = _find_dir("CASMI_CODE_DIR", "structures.parquet")
OUT = Path(os.environ.get("CASMI_OUT", "/kaggle/working/submission.csv"))
sys.path.insert(0, str(CODE / "src"))

from casmi.chem import in_any_window, neutral_mass  # noqa: E402
from casmi.library_search import LibrarySearch  # noqa: E402
from casmi.peak_io import iter_top_k, read_top_k  # noqa: E402
from casmi.submission import fill_by_mass, to_frame  # noqa: E402

PPM = 10.0
log = logging.getLogger("predict")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    structures = pd.read_parquet(CODE / "structures.parquet").set_index("normalized_smiles")
    train = pd.read_parquet(COMP / "train.parquet", columns=["normalized_smiles", "ionization_mode"])
    train = train.join(structures, on="normalized_smiles")
    test = pd.read_parquet(COMP / "test.parquet", columns=["molecule_id", "adduct", "precursor_mz", "ionization_mode"])
    queries = pd.DataFrame(
        {
            "molecule_id": test["molecule_id"].to_numpy(),
            "mass": [neutral_mass(p, a) for p, a in zip(test["precursor_mz"], test["adduct"])],
            "ionization_mode": test["ionization_mode"].astype(str).to_numpy(),
        }
    )
    log.info("test: %d spectra, %d molecules, unknown adducts %d", len(test), test.molecule_id.nunique(), queries["mass"].isna().sum())

    ref_rows = np.flatnonzero(in_any_window(train["mass"].to_numpy(), queries["mass"].to_numpy(), PPM))
    log.info("reference rows in mass windows: %d", len(ref_rows))
    ref_mz, ref_int = read_top_k(COMP / "train.parquet", ref_rows)
    q_peaks = list(iter_top_k(COMP / "test.parquet"))
    q_mz, q_int = np.stack([p[0] for p in q_peaks]), np.stack([p[1] for p in q_peaks])

    ref = pd.DataFrame(
        {
            "ik14c": train["ik14c"].to_numpy()[ref_rows],
            "smiles": train["normalized_smiles"].to_numpy()[ref_rows],
            "mass": train["mass"].to_numpy()[ref_rows],
            "ionization_mode": train["ionization_mode"].astype(str).to_numpy()[ref_rows],
        }
    )
    ranked = LibrarySearch(ref, ref_mz, ref_int, ppm=PPM).rank(queries, q_mz, q_int)

    mol_mass = queries.groupby("molecule_id")["mass"].median().to_dict()
    pool = structures.reset_index().dropna(subset=["mass"]).drop_duplicates("ik14c")[["normalized_smiles", "mass"]]
    ranked = fill_by_mass(ranked, mol_mass, pool.rename(columns={"normalized_smiles": "smiles"}))
    ids = sorted(test["molecule_id"].unique())
    to_frame(ranked, ids).to_csv(OUT, index=False)
    log.info("wrote %s (%d molecules)", OUT, len(ids))


if __name__ == "__main__":
    main()
