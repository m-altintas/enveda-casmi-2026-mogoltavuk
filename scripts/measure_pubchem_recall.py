"""Candidate recall of the PubChem tier on the CV splits, and a spectrum-free popularity ranking.

For each query molecule: neutral mass = median over its spectra (precursor m/z and adduct), then
the PubChem window at several ppm widths. Reports whether the answer is in the window, how
crowded the window is, and where the answer ranks when candidates are sorted by documentation
alone. Answer matching is on the InChIKey14 (raw dataset key or metric key), a slight
under-count for tautomers the metric would merge.

Writes results/pubchem_recall.json and results/pubchem_recall_<split>.parquet.
"""

import argparse
import json
import logging

import numpy as np
import pandas as pd

from casmi.chem import neutral_mass
from casmi.data import ROOT, STRUCTURE_MASS, load_train_meta
from casmi.evaluation import summarize
from casmi.pubchem import CandidateDB
from casmi.scoring import MAX_RANK
from casmi.splits import KEY, Split

log = logging.getLogger(__name__)
PRIOR_DIR = ROOT / "data" / "external" / "pubchem_prior"
SPLITS = ROOT / "data" / "splits"
RESULTS = ROOT / "results"
SCORES = {
    "sid_pmid": lambda w: w["lsid"] + w["lpmid"],
    "pmid": lambda w: w["lpmid"],
    "sid": lambda w: w["lsid"],
}


def expected_rank(scores: np.ndarray, hit: np.ndarray) -> float:
    """Rank of the best answer row with ties broken at random (expected value); inf if absent."""
    if not hit.any():
        return float("inf")
    s = scores[hit].max()
    return 1.0 + float((scores > s).sum()) + (float((scores == s).sum()) - 1.0) / 2.0


def molecule_masses(meta: pd.DataFrame, split: Split) -> pd.Series:
    q = meta.iloc[split.query_rows]
    m = [neutral_mass(p, a) for p, a in zip(q["precursor_mz"], q["adduct"].astype(str))]
    return pd.Series(m, index=q[KEY].to_numpy()).groupby(level=0).median()


def answer_keys(meta: pd.DataFrame, split: Split) -> dict[str, set[str]]:
    q = meta.iloc[split.query_rows]
    keys = q.groupby(KEY)["inchikey14"].agg(set).to_dict()
    return {k: v | {k} for k, v in keys.items()}


def measure(db: CandidateDB, masses: pd.Series, keys: dict, true_mass: pd.Series, ppms) -> pd.DataFrame:
    rows = []
    for mol, mass in masses.items():
        rec = {"molecule": mol, "mass": mass, "mass_err_ppm": (mass - true_mass[mol]) / true_mass[mol] * 1e6}
        for ppm in ppms:
            w = db.window(mass, ppm, with_smiles=False)
            hit = w["ik14"].isin(keys[mol]).to_numpy()
            rec[f"n_{ppm}"] = len(w)
            rec[f"hit_{ppm}"] = bool(hit.any())
            for name, fn in SCORES.items():
                rec[f"rank_{name}_{ppm}"] = expected_rank(fn(w).to_numpy(np.float32), hit)
        rows.append(rec)
    return pd.DataFrame(rows)


def report(df: pd.DataFrame, ppms) -> dict:
    out = {"n": len(df), "abs_mass_err_ppm_p50": float(df["mass_err_ppm"].abs().median()),
           "abs_mass_err_ppm_p99": float(df["mass_err_ppm"].abs().quantile(0.99))}
    for ppm in ppms:
        out[f"recall_{ppm}ppm"] = float(df[f"hit_{ppm}"].mean())
        out[f"candidates_{ppm}ppm_p50"] = float(df[f"n_{ppm}"].median())
        out[f"candidates_{ppm}ppm_p90"] = float(df[f"n_{ppm}"].quantile(0.9))
        for name in SCORES:
            r = df[f"rank_{name}_{ppm}"].to_numpy()
            rr = pd.Series(np.where(r <= MAX_RANK, 1.0 / r, 0.0))
            s = summarize(rr)
            out[f"pop_{name}_{ppm}ppm"] = {k: round(v, 4) for k, v in s.items() if k != "n"}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppm", type=float, nargs="+", default=[5.0, 10.0, 20.0])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    meta = load_train_meta()
    true_mass = (
        pd.read_parquet(STRUCTURE_MASS).set_index("normalized_smiles")["mass"]
    )
    db = CandidateDB.open(PRIOR_DIR, smiles=False)
    results = {}
    for name in ("np_examples", "holdout_2000_s0"):
        split = Split.load(SPLITS / f"{name}.npz")
        tm = pd.Series({k: true_mass[s] for k, s in split.truth.items()})
        df = measure(db, molecule_masses(meta, split), answer_keys(meta, split), tm, args.ppm)
        df.to_parquet(RESULTS / f"pubchem_recall_{name}.parquet")
        results[name] = report(df, args.ppm)
        log.info("%s %s", name, json.dumps(results[name], indent=1))
    (RESULTS / "pubchem_recall.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
