"""Stream top-k peaks for selected rows of a spectra parquet without loading every spectrum."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from casmi.peaks import TOP_K, top_k_peaks

PEAK_COLUMNS = ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"]


def _rows_of(batch: pa.RecordBatch) -> Iterator[tuple[np.ndarray, np.ndarray, float]]:
    mz_col, int_col = batch.column(0), batch.column(1)
    # flatten() and rebased offsets stay correct even if pyarrow hands us a sliced array
    offsets = mz_col.offsets.to_numpy() - mz_col.offsets[0].as_py()
    if not np.array_equal(offsets, int_col.offsets.to_numpy() - int_col.offsets[0].as_py()):
        raise ValueError("m/z and intensity arrays are misaligned")
    mz_vals, int_vals = mz_col.flatten().to_numpy(), int_col.flatten().to_numpy()
    precursor = batch.column(2).to_numpy()
    for i in range(batch.num_rows):
        lo, hi = offsets[i], offsets[i + 1]
        yield mz_vals[lo:hi], int_vals[lo:hi], precursor[i]


def iter_top_k(path: Path, k: int = TOP_K, batch_size: int = 50_000) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Top-k peaks of every row, in file order."""
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=PEAK_COLUMNS):
        for mz, inten, prec in _rows_of(batch):
            yield top_k_peaks(mz, inten, prec, k)


def read_top_k(
    path: Path, rows: np.ndarray, k: int = TOP_K, batch_size: int = 50_000
) -> tuple[np.ndarray, np.ndarray]:
    """Top-k peaks of `rows` (positional ids), returned in the order of `rows`."""
    rows = np.asarray(rows, dtype=np.int64)
    out_mz = np.zeros((len(rows), k), dtype=np.float32)
    out_int = np.zeros((len(rows), k), dtype=np.float32)
    if len(rows) == 0:
        return out_mz, out_int
    slot = {int(r): i for i, r in enumerate(rows)}
    start = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=PEAK_COLUMNS):
        end = start + batch.num_rows
        if any(start <= r < end for r in slot):
            for offset, (mz, inten, prec) in enumerate(_rows_of(batch)):
                i = slot.get(start + offset)
                if i is not None:
                    out_mz[i], out_int[i] = top_k_peaks(mz, inten, prec, k)
        start = end
    return out_mz, out_int
