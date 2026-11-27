import numpy as np

from casmi.dreams import N_PEAKS, PREC_INTENS, preprocess


def test_preprocess_compacts_peaks_and_prepends_precursor():
    mz = np.array([[0, 100, 0, 150], [50, 60, 0, 0]], np.float32)
    it = np.array([[0, 2, 0, 4], [1, 3, 0, 0]], np.float32)
    x = preprocess(mz, it, np.array([300.0, 200.0]))
    assert x.shape == (2, N_PEAKS + 1, 2) and x.dtype == np.float32
    assert np.allclose(x[0, 0], [300.0, PREC_INTENS])
    assert np.allclose(x[0, 1:3], [[100, 0.5], [150, 1.0]])
    assert np.allclose(x[1, 1:3], [[50, 1 / 3], [60, 1.0]])
    assert (x[:, 3:] == 0).all()


def test_preprocess_empty_spectrum_gives_nan_intensities():
    x = preprocess(np.zeros((1, 4), np.float32), np.zeros((1, 4), np.float32), np.array([100.0]))
    assert np.isnan(x[0, 1:5, 1]).all()
