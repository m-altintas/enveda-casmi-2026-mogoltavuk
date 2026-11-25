"""Entropy-similarity search cache for the CV splits (casmi.entropy).

One Flash entropy index per ionization mode over every keyed library spectrum, shared by all
splits. For each query spectrum of each split, rows are stored with their open and hybrid
similarity in three groups (`kind`):

- `win`: reference rows whose structure mass lies within --ppm of the molecule's neutral mass
  (median over its spectra), restricted to the S1 reference (S2 is a subset: mask at feature time);
- `S1`, `S2`: the --k best rows by open and the --k best by hybrid among rows of another structure
  that the scenario's reference allows (analog candidates).

Feature recipes are computed from this cache, so they can change without searching again.
Writes results/entropy_<split>.parquet (q_row, ref_row, kind, open, hybrid).
"""

import argparse
import logging
import resource
import time

import numpy as np
import pandas as pd

from casmi.chem import neutral_mass
from casmi.data import PEAKS_INT, PEAKS_MZ, ROOT, STRUCTURE_MASS, load_train_meta
from casmi.entropy import EntropyIndex, search_records
from casmi.splits import KEY, Split

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
SPLITS = ROOT / "data" / "splits"


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def molecule_mass(meta: pd.DataFrame, q_rows: np.ndarray) -> pd.Series:
    """Median neutral mass per query molecule (key), as casmi.library_search uses."""
    q = meta.iloc[q_rows]
    m = [neutral_mass(p, a) for p, a in zip(q["precursor_mz"], q["adduct"].astype(str))]
    return pd.Series(m, index=q[KEY].to_numpy()).groupby(level=0).median()


def split_records(idx: EntropyIndex, lib_rows: np.ndarray, meta, mz, it, split: Split, k: int, ppm: float) -> pd.DataFrame:
    """Cache rows for one split's queries in the index's mode (lib_rows = the index's row ids)."""
    keys = meta[KEY].to_numpy()
    lib_keys, lib_mass = keys[lib_rows], meta["mass"].to_numpy()[lib_rows]
    allowed = {s: np.isin(lib_rows, split.reference_rows(meta, s)) for s in ("S1", "S2")}
    mol_mass = molecule_mass(meta, split.query_rows)
    mode = meta["ionization_mode"].astype(str).to_numpy()
    q_rows = split.query_rows[mode[split.query_rows] == mode[lib_rows[0]]]
    log.info("%s: %d queries", split.name, len(q_rows))
    return search_records(idx, lib_rows, lib_mass, q_rows, meta["precursor_mz"].to_numpy()[q_rows], mz[q_rows], it[q_rows],
                          mol_mass.reindex(keys[q_rows]).to_numpy(), allowed["S1"], allowed, k, ppm,
                          lib_keys=lib_keys, q_keys=keys[q_rows])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", nargs="+", default=["np_examples", "holdout_2000_s0", "sim3000_s1_k0",
                                                    "sim3000_s1_k1", "sim3000_s1_k2", "sim3000_s1_k3"])
    ap.add_argument("--k", type=int, default=500, help="analog rows kept per query, per method and scenario")
    ap.add_argument("--ppm", type=float, default=10.0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    meta = load_train_meta()
    meta["mass"] = meta["normalized_smiles"].map(pd.read_parquet(STRUCTURE_MASS).set_index("normalized_smiles")["mass"])
    mz = np.load(PEAKS_MZ, mmap_mode="r")
    it = np.load(PEAKS_INT, mmap_mode="r")
    splits = [Split.load(SPLITS / f"{n}.npz") for n in args.splits]
    mode = meta["ionization_mode"].astype(str).to_numpy()
    keyed = pd.notna(meta[KEY]).to_numpy()
    parts: dict[str, list[pd.DataFrame]] = {sp.name: [] for sp in splits}
    for m in np.unique(mode):
        lib_rows = np.flatnonzero(keyed & (mode == m))
        start = time.time()
        idx = EntropyIndex(mz[lib_rows], it[lib_rows], meta["precursor_mz"].to_numpy()[lib_rows])
        log.info("%s index: %d spectra, %.0fs, max rss %.1f GB", m, len(lib_rows), time.time() - start, rss_gb())
        for sp in splits:
            start = time.time()
            parts[sp.name].append(split_records(idx, lib_rows, meta, mz, it, sp, args.k, args.ppm))
            log.info("%s/%s searched in %.0fs", sp.name, m, time.time() - start)
        del idx
    for sp in splits:
        res = pd.concat(parts[sp.name], ignore_index=True)
        res["kind"] = res["kind"].astype("category")
        res.to_parquet(RESULTS / f"entropy_{sp.name}.parquet")
        log.info("%s: %d rows written", sp.name, len(res))


if __name__ == "__main__":
    main()
