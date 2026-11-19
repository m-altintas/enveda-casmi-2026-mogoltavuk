"""Kaggle inference v2: library cosine + PubChem documentation, ranked by the learned ranker.

Runs offline. Inputs: the competition data, the public dataset
dmitriigluzdov/casmi26-pubchem-popularity-prior (PubChem tier) and our private code dataset
(`src/casmi`, `structures.parquet`, `ranker.txt`). Locally, set CASMI_COMP_DIR, CASMI_CODE_DIR,
CASMI_PUBCHEM_DIR and CASMI_OUT.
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
PUBCHEM = _find_dir("CASMI_PUBCHEM_DIR", "pc_ik14.npy")
OUT = Path(os.environ.get("CASMI_OUT", "/kaggle/working/submission.csv"))
sys.path.insert(0, str(CODE / "src"))

import lightgbm as lgb  # noqa: E402

from casmi.candidates import PPM, merge_tables, pubchem_table  # noqa: E402
from casmi.chem import in_any_window, neutral_mass  # noqa: E402
from casmi.library_search import LibrarySearch  # noqa: E402
from casmi.peak_io import iter_top_k, read_top_k  # noqa: E402
from casmi.pubchem import CandidateDB  # noqa: E402
from casmi.ranker import add_features  # noqa: E402
from casmi.scoring import MAX_RANK  # noqa: E402
from casmi.submission import fill_by_mass, to_frame  # noqa: E402

log = logging.getLogger("predict")


def library_scores(structures: pd.DataFrame, queries: pd.DataFrame) -> pd.DataFrame:
    train = pd.read_parquet(COMP / "train.parquet", columns=["normalized_smiles", "ionization_mode"])
    train = train.join(structures, on="normalized_smiles")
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
    return LibrarySearch(ref, ref_mz, ref_int, ppm=PPM).score_table(queries, q_mz, q_int)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    structures = pd.read_parquet(CODE / "structures.parquet").set_index("normalized_smiles")
    test = pd.read_parquet(COMP / "test.parquet", columns=["molecule_id", "adduct", "precursor_mz", "ionization_mode"])
    queries = pd.DataFrame(
        {
            "molecule_id": test["molecule_id"].to_numpy(),
            "mass": [neutral_mass(p, a) for p, a in zip(test["precursor_mz"], test["adduct"])],
            "ionization_mode": test["ionization_mode"].astype(str).to_numpy(),
        }
    )
    log.info("test: %d spectra, %d molecules", len(test), test.molecule_id.nunique())
    masses = queries.groupby("molecule_id")["mass"].median()

    lib = library_scores(structures, queries)
    pc = pubchem_table(CandidateDB.open(PUBCHEM), masses.dropna(), with_smiles=True)
    raw_key = structures.dropna(subset=["ik14c"]).drop_duplicates("ik14c").set_index("ik14c")["inchikey14"]
    t = add_features(merge_tables(pc, lib, raw_key))
    booster = lgb.Booster(model_file=str(CODE / "ranker.txt"))
    t["score"] = booster.predict(t[booster.feature_name()])
    t["smiles"] = t["lib_smiles"].fillna(t["pc_smiles"])
    t = t.dropna(subset=["smiles"]).sort_values(["molecule_id", "score"], ascending=[True, False], kind="stable")
    ranked = {m: g["smiles"].head(MAX_RANK).tolist() for m, g in t.groupby("molecule_id", sort=True)}
    log.info("candidates: %d rows, molecules with candidates %d", len(t), len(ranked))

    pool = structures.reset_index().dropna(subset=["mass"]).drop_duplicates("ik14c")[["normalized_smiles", "mass"]]
    ranked = fill_by_mass(ranked, masses.to_dict(), pool.rename(columns={"normalized_smiles": "smiles"}))
    ids = sorted(test["molecule_id"].unique())
    to_frame(ranked, ids).to_csv(OUT, index=False)
    log.info("wrote %s (%d molecules)", OUT, len(ids))


if __name__ == "__main__":
    main()
