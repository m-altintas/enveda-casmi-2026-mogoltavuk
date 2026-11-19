import numpy as np
import pytest

from casmi.fingerprints import N_BITS, morgan_bits, morgan_packed, tanimoto_to_probs

CAFFEINE = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"


def test_morgan_bits_shape_and_validity():
    fp = morgan_bits([CAFFEINE, "not a molecule", "CCO"])
    assert fp.shape == (3, N_BITS) and fp.dtype == np.uint8
    assert fp[0].sum() > 10 and fp[1].sum() == 0 and fp[2].sum() > 0


def test_morgan_bits_parallel_matches_serial():
    smiles = [CAFFEINE, "CCO", "c1ccccc1O"] * 5
    assert np.array_equal(morgan_bits(smiles, n_jobs=2, chunk=4), morgan_bits(smiles))


def test_tanimoto_to_probs():
    fp = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 0]], dtype=np.uint8)
    p = np.array([0.9, 0.8, 0.1, 0.0], dtype=np.float32)
    s = tanimoto_to_probs(p, fp)
    assert s[0] > s[1] and s[2] == 0.0
    assert s[0] == pytest.approx(1.7 / (2 + 1.8 - 1.7))


def test_morgan_packed_matches_packed_bits():
    smiles = [CAFFEINE, "CCO", "bad"] * 3
    expected = np.packbits(morgan_bits(smiles), axis=1)
    assert np.array_equal(morgan_packed(smiles), expected)
    assert np.array_equal(morgan_packed(smiles, n_jobs=2, chunk=4), expected)
