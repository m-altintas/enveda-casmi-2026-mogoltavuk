import numpy as np
import pandas as pd

from casmi.peak_io import read_top_k


def test_reads_only_requested_rows_across_batches(tmp_path):
    df = pd.DataFrame(
        {
            "ms2_mzs": [[10.0 + i, 20.0 + i] for i in range(7)],
            "ms2_normalized_intensities": [[1.0, 0.5]] * 7,
            "precursor_mz": [100.0] * 7,
        }
    )
    path = tmp_path / "t.parquet"
    df.to_parquet(path, row_group_size=3)
    mz, it = read_top_k(path, np.array([5, 1, 6]), k=4, batch_size=2)
    assert mz.shape == (3, 4)
    assert mz[:, 0].tolist() == [15.0, 11.0, 16.0]  # order follows the requested rows
    assert it[0].tolist() == [1.0, 0.5, 0.0, 0.0]


def test_empty_request(tmp_path):
    df = pd.DataFrame({"ms2_mzs": [[1.0]], "ms2_normalized_intensities": [[1.0]], "precursor_mz": [9.0]})
    df.to_parquet(tmp_path / "t.parquet")
    mz, _ = read_top_k(tmp_path / "t.parquet", np.array([], dtype=int), k=2)
    assert mz.shape == (0, 2)
