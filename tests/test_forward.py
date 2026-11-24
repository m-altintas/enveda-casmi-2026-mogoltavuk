import math

import numpy as np
import pytest

from casmi.forward import formula_reorder, merge_peaks, tolerance_cosine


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


def _order(mol, score):
    import pandas as pd

    d = pd.DataFrame({"m": mol, "s": score, "i": np.arange(len(score))})
    return d.sort_values(["m", "s"], ascending=[True, False])["i"].tolist()


def test_formula_reorder_swaps_only_within_formula_group():
    mol = np.array(["a"] * 4)
    score = np.array([4.0, 3.0, 2.0, 1.0])
    formula = np.array(["C6", "C7", "C6", "C7"])
    feat = np.array([0.0, 0.0, 1.0, 1.0])  # favours rows 2 and 3
    new = formula_reorder(mol, score, formula, feat, weight=10.0, top=4)
    # C6 keeps slots 1 and 3, C7 keeps slots 2 and 4; within each, the feature wins
    assert _order(mol, new) == [2, 3, 0, 1]
    assert sorted(new) == sorted(score)


def test_formula_reorder_zero_weight_and_missing_feature_keep_order():
    mol = np.array(["a"] * 3 + ["b"] * 2)
    score = np.array([3.0, 2.0, 1.0, 2.0, 1.0])
    formula = np.array(["X"] * 5)
    feat = np.array([0.0, 1.0, 2.0, np.nan, np.nan])
    assert np.array_equal(formula_reorder(mol, score, formula, feat, weight=0.0, top=3), score)
    new = formula_reorder(mol, score, formula, feat, weight=1.0, top=3)
    assert np.array_equal(new[3:], score[3:])  # no feature for b: unchanged


def test_formula_reorder_leaves_rows_outside_top():
    mol = np.array(["a"] * 3)
    score = np.array([3.0, 2.0, 1.0])
    formula = np.array(["X"] * 3)
    feat = np.array([0.0, 0.0, 5.0])
    new = formula_reorder(mol, score, formula, feat, weight=10.0, top=2)
    assert np.array_equal(new, score)
