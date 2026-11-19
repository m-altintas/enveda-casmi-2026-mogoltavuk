"""Morgan fingerprints of every train structure, one row per metric key (`ik14c`).

Writes data/interim/train_fp_keys.parquet (ik14c, smiles) and data/interim/train_fp.npy
(packed bits, row-aligned with the parquet).
"""

import logging
import os

import numpy as np
import pandas as pd

from casmi.data import INTERIM_DIR, load_train_meta
from casmi.fingerprints import morgan_bits

log = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    meta = load_train_meta()
    keys = meta.dropna(subset=["ik14c"]).groupby("ik14c", sort=True)["normalized_smiles"].min().reset_index()
    keys.columns = ["ik14c", "smiles"]
    log.info("%d structures", len(keys))
    bits = morgan_bits(keys["smiles"].tolist(), n_jobs=max(1, (os.cpu_count() or 2) - 2))
    log.info("empty fingerprints: %d", int((bits.sum(axis=1) == 0).sum()))
    keys.to_parquet(INTERIM_DIR / "train_fp_keys.parquet")
    np.save(INTERIM_DIR / "train_fp.npy", np.packbits(bits, axis=1))


if __name__ == "__main__":
    main()
