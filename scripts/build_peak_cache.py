"""Top-64 peaks of every train spectrum -> two (N, 64) float32 .npy memmaps in data/interim/."""

import logging

import numpy as np
import pyarrow.parquet as pq

from casmi.data import PEAKS_INT, PEAKS_MZ, RAW_DIR
from casmi.peaks import TOP_K, top_k_peaks

log = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    pf = pq.ParquetFile(RAW_DIR / "train.parquet")
    n = pf.metadata.num_rows
    PEAKS_MZ.parent.mkdir(parents=True, exist_ok=True)
    out_mz = np.lib.format.open_memmap(PEAKS_MZ, mode="w+", dtype=np.float32, shape=(n, TOP_K))
    out_int = np.lib.format.open_memmap(PEAKS_INT, mode="w+", dtype=np.float32, shape=(n, TOP_K))
    cols = ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"]
    row = 0
    for batch in pf.iter_batches(batch_size=50_000, columns=cols):
        mz_col, int_col = batch.column(0), batch.column(1)
        # flatten() and rebased offsets stay correct even if pyarrow hands us a sliced array
        offsets = mz_col.offsets.to_numpy() - mz_col.offsets[0].as_py()
        int_offsets = int_col.offsets.to_numpy() - int_col.offsets[0].as_py()
        mz_vals = mz_col.flatten().to_numpy()
        int_vals = int_col.flatten().to_numpy()
        if not np.array_equal(offsets, int_offsets):
            raise ValueError(f"m/z and intensity arrays misaligned in batch at row {row}")
        precursor = batch.column(2).to_numpy()
        for i in range(batch.num_rows):
            lo, hi = offsets[i], offsets[i + 1]
            out_mz[row + i], out_int[row + i] = top_k_peaks(mz_vals[lo:hi], int_vals[lo:hi], precursor[i])
        row += batch.num_rows
        log.info("%d / %d", row, n)
    out_mz.flush()
    out_int.flush()


if __name__ == "__main__":
    main()
