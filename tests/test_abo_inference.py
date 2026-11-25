"""Kernel-side FPNet spectrum cleaning must reproduce the training spec cache."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from casmi.abo.inference import items, read_spectra

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "external" / "abo-train"
TRAIN = ROOT / "data" / "raw" / "train.parquet"


@pytest.mark.skipif(not (CACHE / "spec_off.npy").exists() or not TRAIN.exists(), reason="abo cache or train data missing")
def test_read_spectra_matches_cache(tmp_path: Path) -> None:
    n = 3000
    t = pq.ParquetFile(TRAIN).read_row_group(0).slice(0, n)
    pq.write_table(t, tmp_path / "head.parquet", row_group_size=1000)
    s = read_spectra(tmp_path / "head.parquet")
    off = np.load(CACHE / "spec_off.npy", mmap_mode="r")[: n + 1]
    meta = pd.read_parquet(CACHE / "spec_meta.parquet", columns=["adduct_ix", "mode", "ce_mean", "ce_n"]).iloc[:n]
    assert np.array_equal(s.off, off - off[0])
    assert np.array_equal(s.mz, np.load(CACHE / "spec_mz.npy", mmap_mode="r")[off[0] : off[-1]])
    assert np.array_equal(s.it, np.load(CACHE / "spec_it.npy", mmap_mode="r")[off[0] : off[-1]])
    assert np.array_equal(s.adduct, meta["adduct_ix"].to_numpy())
    assert np.array_equal(s.mode, meta["mode"].to_numpy())
    assert np.allclose(s.ce, meta["ce_mean"].to_numpy(), equal_nan=True)
    assert np.array_equal(s.ce_n, meta["ce_n"].to_numpy())


def test_items_merge_per_polarity(tmp_path: Path) -> None:
    rows = dict(adduct=["[M+H]+", "[M+Na]+", "[M-H]-"], ionization_mode=["positive", "positive", "negative"],
                precursor_mz=[200.0, 222.0, 198.0], collision_energy_ev=[[20.0], None, [10.0, 30.0]],
                ms2_mzs=[[50.0, 100.0, 300.0], [60.0], [70.0, 80.0]],
                ms2_normalized_intensities=[[1.0, 0.5, 0.9], [1.0], [0.2, 1.0]])
    pq.write_table(pa.table(rows), tmp_path / "x.parquet")
    s = read_spectra(tmp_path / "x.parquet")
    single, merged = items(s, np.arange(3))
    assert len(single) == 3 and [m["mode"] for m in merged] == [1.0, -1.0]
    assert 300.0 not in single[0]["mz"]  # above precursor + 2 Da
    assert single[1]["ce_known"] == 0.0 and merged[1]["ce"] == 20.0 and merged[0]["n_merged"] == 2
