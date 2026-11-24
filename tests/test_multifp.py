import numpy as np
import pytest

from casmi.multifp import BLOCKS, N_RAW, full_bits, select_bits

CAFFEINE = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
# Two isomers of C8H10N4O2 would be ideal; theobromine vs caffeine differ in formula, so use
# a positional isomer pair instead (o- vs p-cresol, both C7H8O).
O_CRESOL, P_CRESOL = "Cc1ccccc1O", "Cc1ccc(O)cc1"


def test_blocks_add_up():
    assert N_RAW == sum(size for _, size in BLOCKS)
    assert [name for name, _ in BLOCKS] == ["morgan2", "morgan3", "rdkit6", "maccs"]


def test_full_bits_shape_and_invalid_row():
    fp = full_bits([CAFFEINE, "not a molecule", "CCO"])
    assert fp.shape == (3, N_RAW) and fp.dtype == np.uint8
    assert fp[0].sum() > 20 and fp[1].sum() == 0 and fp[2].sum() > 0


def test_each_block_is_populated():
    fp = full_bits([CAFFEINE])[0]
    start = 0
    for _, size in BLOCKS:
        assert fp[start:start + size].sum() > 0
        start += size


def test_isomers_are_distinguished():
    fp = full_bits([O_CRESOL, P_CRESOL])
    assert not np.array_equal(fp[0], fp[1])


def test_parallel_matches_serial():
    smiles = [CAFFEINE, "CCO", O_CRESOL, "bad"] * 4
    assert np.array_equal(full_bits(smiles, n_jobs=2, chunk=5), full_bits(smiles))


def test_select_bits_by_frequency():
    bits = np.array([[1, 1, 0, 1], [1, 0, 0, 1], [1, 1, 0, 0], [1, 0, 1, 0]], dtype=np.uint8)
    # frequencies 1.0, 0.5, 0.25, 0.5 -> keep 0.2 <= f <= 0.9
    idx = select_bits(bits, min_freq=0.2, max_freq=0.9)
    assert idx.tolist() == [1, 2, 3]


def test_select_bits_rejects_bad_range():
    with pytest.raises(ValueError):
        select_bits(np.zeros((2, 3), dtype=np.uint8), min_freq=0.5, max_freq=0.1)


def test_selected_packed_matches_full_bits():
    from casmi.multifp import selected_packed

    smiles = [CAFFEINE, "CCO", O_CRESOL, "bad"] * 3
    idx = np.array([0, 5, 4096, 9000, N_RAW - 1])
    expected = np.packbits(full_bits(smiles)[:, idx], axis=1)
    assert np.array_equal(selected_packed(smiles, idx), expected)
    assert np.array_equal(selected_packed(smiles, idx, n_jobs=2, chunk=5), expected)
