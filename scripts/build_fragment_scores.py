"""Fragmentation scores (casmi.fragments) for each molecule's top out-of-fold candidates.

Reads results/oof<tag>_<scenario>.parquet (from cv_docweight.py --dump), takes the union of
candidate structures over S1 and S2, fragments each once (two and three bond cuts) and scores it
against every query spectrum of its molecule. The query spectra are the same in both scenarios.

Writes results/frag<tag>.parquet: molecule_id, sid, frag{2,3}_int (explained intensity share)
and frag{2,3}_cnt (explained peak share), averaged over the molecule's spectra.
"""

import argparse
import logging
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_candidate_fps import structure_ids  # noqa: E402

from casmi.data import CANONICAL_KEYS, PEAKS_INT, PEAKS_MZ, ROOT, load_train_meta  # noqa: E402
from casmi.fragments import fragment_masses, ion_masses, spectrum_score  # noqa: E402
from casmi.pubchem import CandidateDB  # noqa: E402
from casmi.splits import KEY, Split  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
PRIOR_DIR = ROOT / "data" / "external" / "pubchem_prior"
DEPTHS = (2, 3)


def _fragment(smiles: str) -> dict[int, np.ndarray | None]:
    return {d: fragment_masses(smiles, d) for d in DEPTHS}


def candidate_smiles(ids: np.ndarray) -> list[str | None]:
    db = CandidateDB.open(PRIOR_DIR)
    parts = {p.name: p for p in db.parts}
    lib = pd.read_parquet(CANONICAL_KEYS).drop_duplicates("ik14c").set_index("ik14c")["normalized_smiles"]
    out = []
    for sid in ids:
        src, key = sid.split(":", 1)
        out.append(lib.get(key) if src == "lib" else parts[src].smiles_of([int(key)])[0])
    return out


def query_spectra(name: str) -> dict[str, list[tuple[np.ndarray, np.ndarray, float, bool]]]:
    """Molecule id -> its query spectra as (mz, intensity, precursor m/z, positive mode)."""
    meta = load_train_meta()
    split = Split.load(ROOT / "data" / "splits" / f"{name}.npz")
    mz = np.load(PEAKS_MZ, mmap_mode="r")
    it = np.load(PEAKS_INT, mmap_mode="r")
    q = meta.iloc[np.sort(split.query_rows)]
    out: dict[str, list] = {}
    for row, key, prec, mode in zip(q.index, q[KEY], q["precursor_mz"], q["ionization_mode"].astype(str)):
        out.setdefault(key, []).append((np.asarray(mz[row]), np.asarray(it[row]), float(prec),
                                        mode.lower().startswith("pos")))
    return out


def score_pair(masses: dict[int, np.ndarray | None], spectra: list) -> dict[str, float]:
    row = {}
    for d in DEPTHS:
        neutral = masses[d]
        if neutral is None or not spectra:
            row[f"frag{d}_int"] = row[f"frag{d}_cnt"] = np.nan
            continue
        ions = {True: ion_masses(neutral, True), False: ion_masses(neutral, False)}
        scores = np.array([spectrum_score(m, i, p, ions[pos]) for m, i, p, pos in spectra])
        row[f"frag{d}_int"], row[f"frag{d}_cnt"] = np.nanmean(scores, axis=0) if np.isfinite(scores).any() else (np.nan, np.nan)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="_oof")
    ap.add_argument("--split", default="holdout_2000_s0")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    start = time.time()
    t = pd.concat([pd.read_parquet(RESULTS / f"oof{args.tag}_{s}.parquet") for s in ("S1", "S2")])
    t = t.assign(sid=structure_ids(t).to_numpy().astype(str))[["molecule_id", "sid"]].drop_duplicates()
    ids = np.unique(t["sid"].to_numpy())
    smiles = candidate_smiles(ids)
    log.info("%d (molecule, structure) pairs, %d structures", len(t), len(ids))
    with Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
        frags = dict(zip(ids, pool.map(_fragment, smiles, chunksize=64)))
    log.info("fragmented in %.0fs; failed %d", time.time() - start, sum(f[2] is None for f in frags.values()))
    spectra = query_spectra(args.split)
    rows = [score_pair(frags[s], spectra.get(m, [])) for m, s in zip(t["molecule_id"], t["sid"])]
    out = pd.concat([t.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out.to_parquet(RESULTS / f"frag{args.tag}.parquet", index=False)
    log.info("wrote %d rows (%.0fs)", len(out), time.time() - start)


if __name__ == "__main__":
    main()
