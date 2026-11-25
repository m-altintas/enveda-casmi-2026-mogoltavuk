"""FPNet candidate fingerprints must reproduce the published pool fingerprints bit for bit."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from casmi.abo.chem import FP_RAW_BITS
from casmi.abo.fingerprints import selected_packed

POOL = Path(__file__).resolve().parents[1] / "data" / "external" / "abo-v2-pool"


def test_invalid_smiles_gives_empty_row() -> None:
    bits = np.arange(FP_RAW_BITS)
    out = selected_packed(["not a smiles", "CCO"], bits)
    assert out.shape == (2, (FP_RAW_BITS + 7) // 8)
    assert out[0].sum() == 0 and out[1].sum() > 0


@pytest.mark.skipif(not (POOL / "pool_fp.npy").exists(), reason="abo-v2-pool not downloaded")
def test_matches_published_pool_fp() -> None:
    meta = pd.read_parquet(POOL / "pool_meta.parquet", columns=["smiles"])
    rows = np.random.default_rng(0).choice(len(meta), 500, replace=False)
    bits = np.load(POOL / "fp_bits.npy")
    ours = selected_packed(meta["smiles"].to_numpy()[rows].tolist(), bits)
    ref = np.load(POOL / "pool_fp.npy", mmap_mode="r")[np.sort(rows)]
    order = np.argsort(rows)
    assert np.array_equal(ours[order], ref)


def test_streamed_write_matches_in_memory(tmp_path: Path) -> None:
    smiles = ["CCO", "c1ccccc1O", "bad", "CC(=O)N"] * 3
    bits = np.arange(0, FP_RAW_BITS, 7)
    from casmi.abo.fingerprints import write_selected_packed

    empty = write_selected_packed(tmp_path / "x.npy", smiles, bits, n_jobs=2, chunk=5)
    assert empty == 3
    assert np.array_equal(np.load(tmp_path / "x.npy"), selected_packed(smiles, bits))
