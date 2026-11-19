import numpy as np
import pytest

from casmi.peaks import binned_matrix, cosine_matrix, top_k_peaks


def test_top_k_drops_peaks_above_precursor_and_keeps_strongest():
    mz = np.array([50.0, 60.0, 70.0, 80.0, 203.0])
    inten = np.array([0.1, 1.0, 0.5, 0.2, 0.9])
    out_mz, out_int = top_k_peaks(mz, inten, precursor_mz=200.0, k=3)
    assert out_mz.tolist() == [60.0, 70.0, 80.0]  # 203 > precursor + 2 is noise; sorted by m/z
    assert out_int[0] == pytest.approx(1.0)  # renormalised to base peak 1
    assert out_mz.dtype == np.float32


def test_top_k_pads_short_spectra():
    out_mz, out_int = top_k_peaks(np.array([50.0]), np.array([1.0]), precursor_mz=100.0, k=4)
    assert out_mz.tolist() == [50.0, 0.0, 0.0, 0.0]
    assert out_int.tolist() == [1.0, 0.0, 0.0, 0.0]


def test_cosine_is_one_for_identical_and_zero_for_disjoint():
    mz = np.array([[50.0, 60.0, 0.0], [50.0, 60.0, 0.0], [70.0, 80.0, 0.0]], dtype=np.float32)
    it = np.array([[1.0, 0.5, 0.0], [1.0, 0.5, 0.0], [1.0, 1.0, 0.0]], dtype=np.float32)
    x = binned_matrix(mz, it)
    sim = cosine_matrix(x[:1], x)
    assert sim.shape == (1, 3)
    assert sim[0].tolist() == pytest.approx([1.0, 1.0, 0.0])


def test_cosine_ignores_tiny_mass_jitter_within_a_bin():
    mz = np.array([[100.001, 0.0], [100.003, 0.0]], dtype=np.float32)
    it = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    x = binned_matrix(mz, it)
    assert cosine_matrix(x[:1], x[1:])[0, 0] == pytest.approx(1.0)


def test_empty_spectrum_has_zero_similarity():
    mz = np.zeros((2, 3), dtype=np.float32)
    it = np.zeros((2, 3), dtype=np.float32)
    mz[1, 0], it[1, 0] = 50.0, 1.0
    x = binned_matrix(mz, it)
    assert cosine_matrix(x[:1], x)[0].tolist() == [0.0, 0.0]
