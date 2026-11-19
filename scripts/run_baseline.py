"""Evaluate the spectral library search baseline on the saved splits.

Writes results/baseline_library_search.json.
"""

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd

from casmi.chem import neutral_mass
from casmi.data import PEAKS_INT, PEAKS_MZ, ROOT, STRUCTURE_MASS, load_train_meta
from casmi.evaluation import summarize
from casmi.library_search import LibrarySearch
from casmi.scoring import reciprocal_ranks
from casmi.splits import KEY, Split

log = logging.getLogger(__name__)
SPLITS = ROOT / "data" / "splits"
RESULTS = ROOT / "results"


def _in_any_window(values: np.ndarray, centers: np.ndarray, ppm: float) -> np.ndarray:
    """Mask of `values` lying within `ppm` of at least one of `centers`."""
    centers = np.sort(centers[np.isfinite(centers)])
    idx = np.clip(np.searchsorted(centers, values), 1, len(centers) - 1)
    nearest = np.minimum(np.abs(values - centers[idx - 1]), np.abs(values - centers[idx]))
    return nearest <= values * ppm * 1e-6


def evaluate(meta, mz, it, split: Split, scenario: str, ppm: float) -> dict:
    q = meta.iloc[split.query_rows]
    queries = pd.DataFrame(
        {
            "molecule_id": q[KEY].to_numpy(),
            "mass": [neutral_mass(p, a) for p, a in zip(q["precursor_mz"], q["adduct"].astype(str))],
            "ionization_mode": q["ionization_mode"].astype(str).to_numpy(),
        }
    )
    ref_rows = split.reference_rows(meta, scenario)
    ref_rows = ref_rows[_in_any_window(meta["mass"].to_numpy()[ref_rows], queries["mass"].to_numpy(), ppm)]
    ref = pd.DataFrame(
        {
            KEY: meta[KEY].to_numpy()[ref_rows],
            "smiles": meta["normalized_smiles"].to_numpy()[ref_rows],
            "mass": meta["mass"].to_numpy()[ref_rows],
            "ionization_mode": meta["ionization_mode"].astype(str).to_numpy()[ref_rows],
        }
    )
    search = LibrarySearch(ref, mz[ref_rows], it[ref_rows], ppm=ppm, exclude=split.excluded_structures(scenario))
    ranked = search.rank(queries, mz[split.query_rows], it[split.query_rows])
    rr = reciprocal_ranks(ranked, split.truth)
    n_cands = pd.Series({m: len(v) for m, v in ranked.items()})
    return {**summarize(rr), "ref_rows": int(len(ref_rows)), "median_candidates": float(n_cands.median())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppm", type=float, default=10.0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    meta = load_train_meta()
    masses = pd.read_parquet(STRUCTURE_MASS).set_index("normalized_smiles")["mass"]
    meta["mass"] = meta["normalized_smiles"].map(masses)
    mz = np.load(PEAKS_MZ, mmap_mode="r")
    it = np.load(PEAKS_INT, mmap_mode="r")

    results = {}
    for name in ("np_examples", "holdout_2000_s0"):
        split = Split.load(SPLITS / f"{name}.npz")
        for scenario in ("S1", "S2"):  # S3 equals S2 for a method without candidate databases
            start = time.time()
            res = evaluate(meta, mz, it, split, scenario, args.ppm)
            res["seconds"] = round(time.time() - start, 1)
            results[f"{name}/{scenario}"] = res
            log.info("%s/%s %s", name, scenario, json.dumps({k: round(v, 4) for k, v in res.items()}))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "baseline_library_search.json").write_text(json.dumps({"ppm": args.ppm, **results}, indent=2))


if __name__ == "__main__":
    main()
