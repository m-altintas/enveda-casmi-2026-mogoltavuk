"""Top-64 peaks of every train spectrum -> two (N, 64) float32 .npy memmaps in data/interim/."""

import numpy as np
import pyarrow.parquet as pq

from casmi.data import PEAKS_INT, PEAKS_MZ, RAW_DIR
from casmi.peak_io import iter_top_k
from casmi.peaks import TOP_K


def main() -> None:
    path = RAW_DIR / "train.parquet"
    n = pq.ParquetFile(path).metadata.num_rows
    PEAKS_MZ.parent.mkdir(parents=True, exist_ok=True)
    out_mz = np.lib.format.open_memmap(PEAKS_MZ, mode="w+", dtype=np.float32, shape=(n, TOP_K))
    out_int = np.lib.format.open_memmap(PEAKS_INT, mode="w+", dtype=np.float32, shape=(n, TOP_K))
    for row, (mz, inten) in enumerate(iter_top_k(path)):
        out_mz[row], out_int[row] = mz, inten
    out_mz.flush()
    out_int.flush()


if __name__ == "__main__":
    main()
