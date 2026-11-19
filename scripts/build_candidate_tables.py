"""Candidate tables for fusion: library cosine + PubChem documentation (+ fingerprint score).

For every CV split and scenario (S1, S2): one row per (molecule, structure) from the union of
the library candidates (cosine against the scenario's reference spectra) and the PubChem
window capped at the `--cap` best-documented structures. Structures are joined on the raw
InChIKey14 (PubChem's key). If results/cands_<model>_<split>.parquet exists, its `tani` column
is joined too.

Writes results/table_<split>_<scenario>.parquet.
"""

import argparse
import logging
import time

import numpy as np
import pandas as pd

from casmi.chem import in_any_window, neutral_mass
from casmi.data import PEAKS_INT, PEAKS_MZ, ROOT, STRUCTURE_MASS, load_train_meta
from casmi.library_search import LibrarySearch
from casmi.pubchem import CandidateDB
from casmi.splits import KEY, Split

log = logging.getLogger(__name__)
PRIOR_DIR = ROOT / "data" / "external" / "pubchem_prior"
SPLITS = ROOT / "data" / "splits"
RESULTS = ROOT / "results"


def queries_of(meta: pd.DataFrame, split: Split) -> pd.DataFrame:
    q = meta.iloc[split.query_rows]
    return pd.DataFrame(
        {
            "molecule_id": q[KEY].to_numpy(),
            "mass": [neutral_mass(p, a) for p, a in zip(q["precursor_mz"], q["adduct"].astype(str))],
            "ionization_mode": q["ionization_mode"].astype(str).to_numpy(),
        }
    )


def library_table(meta, mz, it, split: Split, scenario: str, queries: pd.DataFrame, ppm: float) -> pd.DataFrame:
    ref_rows = split.reference_rows(meta, scenario)
    ref_rows = ref_rows[in_any_window(meta["mass"].to_numpy()[ref_rows], queries["mass"].to_numpy(), ppm)]
    ref = pd.DataFrame(
        {
            KEY: meta[KEY].to_numpy()[ref_rows],
            "smiles": meta["normalized_smiles"].to_numpy()[ref_rows],
            "mass": meta["mass"].to_numpy()[ref_rows],
            "ionization_mode": meta["ionization_mode"].astype(str).to_numpy()[ref_rows],
        }
    )
    search = LibrarySearch(ref, mz[ref_rows], it[ref_rows], ppm=ppm, exclude=split.excluded_structures(scenario))
    return search.score_table(queries, mz[split.query_rows], it[split.query_rows])


def pubchem_table(db: CandidateDB, masses: pd.Series, ppm: float, cap: int) -> pd.DataFrame:
    frames = []
    for mol, mass in masses.items():
        w = db.window(mass, ppm, with_smiles=False)
        w = w.sort_values(["lsid", "lpmid"], ascending=False, kind="stable").head(cap)
        frames.append(w.assign(molecule_id=mol))
    out = pd.concat(frames, ignore_index=True)
    out["pop"] = out["lsid"] + out["lpmid"]
    return out[["molecule_id", "ik14", "lsid", "lpmid", "pop", "part", "row"]]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ppm", type=float, default=10.0)
    p.add_argument("--cap", type=int, default=5000)
    p.add_argument("--model", default="fpmlp_v1")
    p.add_argument("--splits", nargs="+", default=["np_examples", "holdout_2000_s0"])
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    meta = load_train_meta()
    meta["mass"] = meta["normalized_smiles"].map(pd.read_parquet(STRUCTURE_MASS).set_index("normalized_smiles")["mass"])
    raw_key = meta.groupby(KEY)["inchikey14"].agg(lambda s: s.value_counts().index[0])
    mz = np.load(PEAKS_MZ, mmap_mode="r")
    it = np.load(PEAKS_INT, mmap_mode="r")
    db = CandidateDB.open(PRIOR_DIR, smiles=False)

    for name in args.splits:
        split = Split.load(SPLITS / f"{name}.npz")
        queries = queries_of(meta, split)
        masses = queries.groupby("molecule_id")["mass"].median()
        start = time.time()
        pc = pubchem_table(db, masses, args.ppm, args.cap)
        log.info("%s pubchem rows %d (%.0fs)", name, len(pc), time.time() - start)
        fp_path = RESULTS / f"cands_{args.model}_{name}.parquet"
        if fp_path.exists():
            fp = pd.read_parquet(fp_path, columns=["molecule", "ik14", "tani"]).rename(columns={"molecule": "molecule_id"})
            pc = pc.merge(fp, on=["molecule_id", "ik14"], how="left")
        q = meta.iloc[split.query_rows]
        answers = q.groupby(KEY)["inchikey14"].agg(set).to_dict()
        for scenario in ("S1", "S2"):
            start = time.time()
            lib = library_table(meta, mz, it, split, scenario, queries, args.ppm)
            lib["ik14"] = lib[KEY].map(raw_key)
            lib = lib.groupby(["molecule_id", "ik14"], as_index=False).agg(cos=("cos", "max"), lib_key=(KEY, "first"))
            t = pc.merge(lib, on=["molecule_id", "ik14"], how="outer")
            t["pop"] = t["pop"].fillna(0.0)
            t["hit"] = [
                (k in answers[m]) or (lk == m) for m, k, lk in zip(t["molecule_id"], t["ik14"], t["lib_key"])
            ]
            t = t.sort_values("molecule_id", kind="stable").reset_index(drop=True)
            t.to_parquet(RESULTS / f"table_{name}_{scenario}.parquet")
            log.info("%s/%s rows %d, lib-only rows %d, molecules with a hit %d/%d (%.0fs)", name, scenario, len(t),
                     int(t["part"].isna().sum()), int(t.groupby("molecule_id")["hit"].any().sum()), len(masses),
                     time.time() - start)


if __name__ == "__main__":
    main()
