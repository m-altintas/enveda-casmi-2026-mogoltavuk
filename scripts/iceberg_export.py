"""Export ICEBERG scoring jobs for a CV split (run in the casmi-2026 env).

ICEBERG lives in its own env (casmi-2026-iceberg, RDKit 2025.03), so this script writes plain
parquet inputs for scripts/iceberg_score.py:

- results/iceberg_jobs<tag>.parquet: molecule_id, sid, smiles, rank for the top `--top` candidates
  of each molecule in oof<tag>_S1/S2 (union over the two scenarios).
- results/iceberg_queries_<split>.parquet: one row per query spectrum (molecule_id, adduct,
  collision energy, instrument, precursor m/z, peaks).

`--exclude-msg` drops molecules whose answer is in MassSpecGym 1.5, ICEBERG's (and GLACIER's)
training set, so the CV is not inflated by leakage. Jobs carry the candidate's molecular formula;
`--multi-formula` keeps only candidates that share it with another candidate of the same molecule,
the only ones a within-formula reorder can move.
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

sys.path.insert(0, str(Path(__file__).parent))
from build_candidate_fps import structure_ids  # noqa: E402
from build_fragment_scores import candidate_smiles  # noqa: E402

from casmi.data import PEAKS_INT, PEAKS_MZ, RAW_DIR, ROOT, load_train_meta  # noqa: E402
from casmi.splits import KEY, Split  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
MSG_KEYS = ROOT / "data" / "external" / "massspecgym" / "msg15_ik14.parquet"
# competition adduct name -> ICEBERG name
ADDUCT_ALIASES = {"[M+CH2O2-H]-": "[M+CHO2]-"}


def instrument_name(raw: object) -> str:
    s = raw.lower() if isinstance(raw, str) else ""
    if "orbitrap" in s or "hcd" in s or "q exactive" in s:
        return "Orbitrap"
    if "it-ft" in s or "itft" in s or "lumos" in s or "fusion" in s:
        return "IT-FT"
    if "tof" in s:
        return "QTOF"
    return "Unknown"


def formula(smiles: object) -> str | None:
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return CalcMolFormula(mol) if mol is not None else None


def query_table(name: str, keep: set[str] | None) -> pd.DataFrame:
    meta = load_train_meta()
    split = Split.load(ROOT / "data" / "splits" / f"{name}.npz")
    rows = np.sort(split.query_rows)
    q = meta.iloc[rows]
    extra = pq.read_table(RAW_DIR / "train.parquet", columns=["collision_energy_ev", "instrument_type"]).to_pandas()
    extra = extra.iloc[rows]
    mz = np.load(PEAKS_MZ, mmap_mode="r")
    it = np.load(PEAKS_INT, mmap_mode="r")
    out = pd.DataFrame({
        "molecule_id": q[KEY].to_numpy(),
        "row": rows,
        "adduct": [ADDUCT_ALIASES.get(a, a) for a in q["adduct"].astype(str)],
        "ce": [float(np.mean(c)) if c is not None and len(c) else np.nan for c in extra["collision_energy_ev"]],
        "instrument": [instrument_name(i) for i in extra["instrument_type"]],
        "precursor_mz": q["precursor_mz"].to_numpy(float),
        "mz": [np.asarray(mz[r], dtype=float) for r in rows],
        "inten": [np.asarray(it[r], dtype=float) for r in rows],
    })
    return out if keep is None else out[out["molecule_id"].isin(keep)].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="_oof")
    ap.add_argument("--split", default="holdout_2000_s0")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--exclude-msg", action="store_true")
    ap.add_argument("--multi-formula", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    keep = None
    if args.exclude_msg:
        msg = set(pd.read_parquet(MSG_KEYS)["inchikey14"])
        keep = set(Split.load(ROOT / "data" / "splits" / f"{args.split}.npz").truth) - msg
        log.info("%d molecules not in MassSpecGym", len(keep))
    parts = []
    for s in ("S1", "S2"):
        t = pd.read_parquet(RESULTS / f"oof{args.tag}_{s}.parquet")
        t = t.assign(sid=structure_ids(t).to_numpy().astype(str))
        t = t.assign(rank=t.groupby("molecule_id")["score"].rank(ascending=False, method="first"))
        parts.append(t.loc[t["rank"] <= args.top, ["molecule_id", "sid", "rank"]])
    jobs = pd.concat(parts).groupby(["molecule_id", "sid"], as_index=False)["rank"].min()
    if keep is not None:
        jobs = jobs[jobs["molecule_id"].isin(keep)].reset_index(drop=True)
    uniq = np.unique(jobs["sid"].to_numpy())
    smiles = dict(zip(uniq, candidate_smiles(uniq)))
    jobs = jobs.assign(smiles=jobs["sid"].map(smiles))
    jobs = jobs.assign(formula=jobs["smiles"].map(formula))
    if args.multi_formula:
        jobs = jobs[jobs.groupby(["molecule_id", "formula"])["sid"].transform("size") > 1].reset_index(drop=True)
    log.info("%d pairs, %d structures, %d without smiles", len(jobs), len(uniq), jobs["smiles"].isna().sum())
    suffix = "_clean" if args.exclude_msg else ""
    multi = "_multi" if args.multi_formula else ""
    jobs.to_parquet(RESULTS / f"iceberg_jobs{args.tag}{suffix}_top{args.top}{multi}.parquet", index=False)
    q = query_table(args.split, keep)
    log.info("%d query spectra; adducts %s", len(q), q["adduct"].value_counts().to_dict())
    log.info("instruments %s; CE missing %d", q["instrument"].value_counts().to_dict(), q["ce"].isna().sum())
    q.to_parquet(RESULTS / f"iceberg_queries_{args.split}{suffix}.parquet", index=False)


if __name__ == "__main__":
    main()
