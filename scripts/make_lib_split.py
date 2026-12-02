"""Per-library simulation splits, one per query library, in megayak's seven-set layout.

megayak's Engine 2 rows draw queries per library (np 250, gnps 400, riken 300, mona 300, msdial 300,
massbank 300, pluskal_ms2 400 structures). This writes `lib_<lib>` splits whose query spectra all come
from that library: structures seen in >= 2 libraries (so S1 keeps evidence from another library), not in
np-examples or enveda-180, and outside every existing split. np_examples stays the np set.
"""

import argparse
import dataclasses
import logging

import numpy as np

from casmi.data import PEAKS_INT, PEAKS_MZ, ROOT, load_train_meta
from casmi.dedup import find_spectral_copies
from casmi.splits import KEY, NP_LIBS, Split, _build, _eligible_keys

log = logging.getLogger(__name__)
OUT = ROOT / "data" / "splits"
LIB_SETS = {"gnps": 400, "riken": 300, "mona": 300, "msdial": 300, "massbank": 300, "pluskal_ms2": 400}
LIBS = tuple(NP_LIBS) + ("pluskal_ms2",)
CAP = 16  # spectra per structure, as the other sim splits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    meta = load_train_meta()
    taken = set()
    for p in sorted(OUT.glob("*.npz")):
        if not p.stem.startswith("lib_"):
            taken |= Split.load(p).query_keys
    pool, eligible = _eligible_keys(meta, LIBS)
    log.info("eligible structures: %d, taken by existing splits: %d", len(eligible), len(taken))
    rng = np.random.default_rng(args.seed)
    mz = np.load(PEAKS_MZ, mmap_mode="r")
    it = np.load(PEAKS_INT, mmap_mode="r")
    for lib, n in LIB_SETS.items():
        own = pool[pool["ingest_lib"].eq(lib)]
        cand = np.array(sorted(set(own[KEY]).intersection(eligible) - taken))
        keys = rng.choice(cand, size=min(n, len(cand)), replace=False)
        taken |= set(keys)
        rows = []
        for _, g in own[own[KEY].isin(keys)].groupby(KEY, sort=True):
            r = g.index.to_numpy()
            rows.append(rng.choice(r, size=CAP, replace=False) if len(r) > CAP else r)
        split = _build(f"lib_{lib}", meta, np.concatenate(rows))
        split = dataclasses.replace(split, s1_copies=find_spectral_copies(meta, split, mz, it))
        split.save(OUT / f"{split.name}.npz")
        log.info("%s: %d candidates, %d molecules, %d spectra, %d S1 copies", split.name, len(cand),
                 len(split.truth), len(split.query_rows), len(split.s1_copies))


if __name__ == "__main__":
    main()
