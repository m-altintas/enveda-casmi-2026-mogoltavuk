import math

import numpy as np
import pytest

from casmi.forward import merge_peaks, tolerance_cosine


def test_identical_spectra_score_one():
    mz = np.array([100.0, 150.0, 200.0])
    it = np.array([1.0, 0.5, 0.2])
    assert tolerance_cosine(mz, it, mz, it) == pytest.approx(1.0)


def test_within_tolerance_matches_outside_does_not():
    q = np.array([200.0])
    assert tolerance_cosine(q, [1.0], [200.002], [1.0]) == pytest.approx(1.0)  # 10 ppm
    assert tolerance_cosine(q, [1.0], [200.02], [1.0]) == pytest.approx(0.0)  # 100 ppm


def test_unmatched_prediction_lowers_score():
    q, qi = np.array([100.0, 200.0]), np.array([1.0, 1.0])
    full = tolerance_cosine(q, qi, q, qi)
    extra = tolerance_cosine(q, qi, np.array([100.0, 200.0, 300.0]), np.array([1.0, 1.0, 1.0]))
    assert extra < full


def test_unsorted_query_and_nearest_peak():
    q, qi = np.array([300.0, 100.0]), np.array([1.0, 2.0])
    assert tolerance_cosine(q, qi, np.array([100.0, 300.0]), np.array([2.0, 1.0])) == pytest.approx(1.0)


def test_empty_is_nan():
    assert math.isnan(tolerance_cosine([], [], [100.0], [1.0]))
    assert math.isnan(tolerance_cosine([100.0], [1.0], [], []))


def test_merge_peaks_sums_duplicates_and_drops_zeros():
    spec = np.array([[100.00001, 0.5], [100.00002, 0.5], [150.0, 0.0], [200.0, 1.0]])
    mz, it = merge_peaks(spec)
    assert mz.tolist() == [100.0, 200.0]
    assert it.tolist() == pytest.approx([1.0, 1.0])
