"""Fragmentation scores (casmi.fragments) for each molecule's top out-of-fold candidates.

Reads results/oof<tag>_<scenario>.parquet (from cv_docweight.py --dump), takes the union of
candidate structures over S1 and S2, fragments each once per cut depth in --depths (cached in
results/fragmasses<tag>_d<depths>.pkl) and scores it against every query spectrum of its molecule.
The query spectra are the same in both scenarios.

Writes results/frag<tag><out-tag>.parquet: molecule_id, sid, frag<d>_int (explained intensity
share) and frag<d>_cnt (explained peak share) per depth, and fragw (depth-weighted share),
averaged over the molecule's spectra.
"""

import argparse
import logging
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_candidate_fps import structure_ids  # noqa: E402

from casmi.data import CANONICAL_KEYS, PEAKS_INT, PEAKS_MZ, ROOT, load_train_meta  # noqa: E402
from casmi.fragments import fragment_masses_by_depth, ion_masses, spectrum_score, structure_fragw  # noqa: E402
from casmi.pubchem import CandidateDB  # noqa: E402
from casmi.splits import KEY, Split  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
PRIOR_DIR = ROOT / "data" / "external" / "pubchem_prior"


def _fragment(job: tuple[str, tuple[int, ...]]) -> dict[int, np.ndarray | None]:
    smiles, depths = job
    return fragment_masses_by_depth(smiles, depths)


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


def score_pair(masses: dict[int, np.ndarray | None], spectra: list, ppm: float, h_shift: int) -> dict[str, float]:
    depths = sorted(masses)
    row = {f"frag{d}_{k}": np.nan for d in depths for k in ("int", "cnt")} | {"fragw": np.nan}
    if not spectra or any(masses[d] is None for d in depths):
        return row
    ions = {(d, pos): ion_masses(masses[d], pos, h_shift) for d in depths for pos in (True, False)}
    for d in depths:
        scores = np.array([spectrum_score(m, i, p, ions[d, pos], ppm) for m, i, p, pos in spectra])
        if np.isfinite(scores).any():
            row[f"frag{d}_int"], row[f"frag{d}_cnt"] = np.nanmean(scores, axis=0)
    row["fragw"] = structure_fragw(masses, spectra, ppm, h_shift)  # same code path as inference
    return row


def load_fragments(ids: np.ndarray, depths: tuple[int, ...], cache: Path) -> dict:
    """Fragment masses per structure id; only structures missing from `cache` are fragmented."""
    frags: dict = {}
    if cache.exists():
        with cache.open("rb") as f:
            frags = pickle.load(f)
    missing = [i for i in ids if i not in frags]
    log.info("fragment cache %s: %d cached, %d to fragment", cache.name, len(ids) - len(missing), len(missing))
    if not missing:
        return frags
    smiles = candidate_smiles(np.asarray(missing))
    with Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
        new = dict(zip(missing, pool.map(_fragment, [(s, depths) for s in smiles], chunksize=64)))
    frags = {**frags, **new}
    with cache.open("wb") as f:
        pickle.dump(frags, f)
    return frags


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="_oof")
    ap.add_argument("--out-tag", default="")
    ap.add_argument("--split", default="holdout_2000_s0")
    ap.add_argument("--depths", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--ppm", type=float, default=15.0)
    ap.add_argument("--h-shift", type=int, default=2)
    ap.add_argument("--cache-tag", default=None, help="reuse results/fragmasses<cache-tag>_d<depths>.pkl (default: --tag)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    start = time.time()
    t = pd.concat([pd.read_parquet(RESULTS / f"oof{args.tag}_{s}.parquet") for s in ("S1", "S2")])
    t = t.assign(sid=structure_ids(t).to_numpy().astype(str))[["molecule_id", "sid"]].drop_duplicates()
    ids = np.unique(t["sid"].to_numpy())
    depths = tuple(sorted(args.depths))
    log.info("%d (molecule, structure) pairs, %d structures", len(t), len(ids))
    frags = load_fragments(ids, depths, RESULTS / f"fragmasses{args.cache_tag or args.tag}_d{''.join(map(str, depths))}.pkl")
    log.info("fragments ready in %.0fs; failed %d", time.time() - start,
             sum(f[depths[-1]] is None for f in frags.values()))
    spectra = query_spectra(args.split)
    rows = [score_pair(frags[s], spectra.get(m, []), args.ppm, args.h_shift) for m, s in zip(t["molecule_id"], t["sid"])]
    out = pd.concat([t.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out.to_parquet(RESULTS / f"frag{args.tag}{args.out_tag}.parquet", index=False)
    log.info("wrote %d rows (%.0fs)", len(out), time.time() - start)


if __name__ == "__main__":
    main()
