"""Simulation splits for ranker training (gap-closing plan item 3.1).

Samples structures the same way as the holdout (seen in >= 2 NP libraries, not in np-examples or
enveda-180), excluding every structure of the existing CV splits, and writes them as `--shards`
separate splits `sim<n>_s<seed>_k<i>` so the feature stages can run per shard in parallel.
Spectrum models used on these splits must be trained without their structures
(`train_contrastive.py --exclude-splits`).
"""

import argparse
import dataclasses
import logging

import numpy as np

from casmi.data import PEAKS_INT, PEAKS_MZ, ROOT, load_train_meta
from casmi.dedup import find_spectral_copies
from casmi.splits import NP_LIBS, Split, _build, _eligible_keys, _pick_rows

log = logging.getLogger(__name__)
OUT = ROOT / "data" / "splits"
CV_SPLITS = ("np_examples", "holdout_2000_s0")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    meta = load_train_meta()
    taken = set().union(*(Split.load(OUT / f"{n}.npz").query_keys for n in CV_SPLITS))
    pool, eligible = _eligible_keys(meta, NP_LIBS)
    eligible = np.array([k for k in eligible if k not in taken])
    log.info("eligible structures outside the CV splits: %d", len(eligible))
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(eligible, size=min(args.n, len(eligible)), replace=False)
    mz = np.load(PEAKS_MZ, mmap_mode="r")
    it = np.load(PEAKS_INT, mmap_mode="r")
    for i, keys in enumerate(np.array_split(chosen, args.shards)):
        split = _build(f"sim{args.n}_s{args.seed}_k{i}", meta, _pick_rows(pool, np.sort(keys), rng, 16))
        split = dataclasses.replace(split, s1_copies=find_spectral_copies(meta, split, mz, it))
        split.save(OUT / f"{split.name}.npz")
        log.info("%s: %d molecules, %d spectra, %d S1 copies", split.name, len(split.truth),
                 len(split.query_rows), len(split.s1_copies))


if __name__ == "__main__":
    main()
