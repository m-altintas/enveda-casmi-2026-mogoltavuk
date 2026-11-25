import numpy as np
import pytest
from ms_entropy import calculate_entropy_similarity

from casmi.entropy import EntropyIndex, padded_to_peaks, top_rows

PREC = 300.0
BASE = np.array([[80.05, 0.3], [121.07, 1.0], [150.02, 0.5], [205.11, 0.8], [260.13, 0.2]], dtype=np.float32)
OTHER = np.array([[60.0, 1.0], [99.9, 0.4], [177.3, 0.7]], dtype=np.float32)


def _pad(peaks_list, k=8):
    mz = np.zeros((len(peaks_list), k), np.float32)
    it = np.zeros((len(peaks_list), k), np.float32)
    for i, p in enumerate(peaks_list):
        mz[i, :len(p)], it[i, :len(p)] = p[:, 0], p[:, 1]
    return mz, it


def _shifted(peaks, d):
    """Copy whose high-mass fragments (containing the modification) and precursor move by d."""
    out = peaks.copy()
    out[out[:, 0] > 140, 0] += d
    return out


def test_padded_to_peaks_drops_padding():
    mz, it = _pad([BASE])
    p = padded_to_peaks(mz[0], it[0])
    assert p.shape == (5, 2)
    np.testing.assert_allclose(p, BASE)


def test_self_similarity_is_one_and_unrelated_is_low():
    mz, it = _pad([BASE, OTHER])
    idx = EntropyIndex(mz, it, np.array([PREC, PREC]))
    s = idx.search(PREC, mz[0], it[0])
    assert s["open"][0] == pytest.approx(1.0, abs=1e-5)
    assert s["open"][1] < 0.05


def test_hybrid_matches_shifted_analog_open_does_not():
    d = 14.0157
    lib = [BASE, _shifted(BASE, d)]
    mz, it = _pad(lib)
    idx = EntropyIndex(mz, it, np.array([PREC, PREC + d]))
    s = idx.search(PREC, mz[0], it[0])
    assert s["hybrid"][1] > 0.9
    assert s["open"][1] < 0.6


def test_open_agrees_with_package_pairwise_similarity():
    lib = BASE.copy()
    lib[[0, 3], 1] = [0.9, 0.1]
    mz, it = _pad([OTHER, lib])
    idx = EntropyIndex(mz, it, np.array([PREC, PREC]))
    q = BASE.copy()
    q[1, 1] = 0.2
    qm, qi = _pad([q])
    got = idx.search(PREC, qm[0], qi[0])["open"][1]
    ref = calculate_entropy_similarity(q, lib, ms2_tolerance_in_da=0.02, max_mz=PREC - 1.6)
    assert 0.2 < ref < 0.99
    assert got == pytest.approx(ref, abs=1e-4)


def test_row_order_survives_sorting_chunking_and_empty_spectra():
    empty = np.array([[PREC + 1.0, 1.0]], np.float32)  # removed by precursor cleaning
    lib = [OTHER, BASE, empty, _shifted(BASE, 14.0157), BASE]
    prec = np.array([400.0, PREC, 200.0, PREC + 14.0157, PREC])
    mz, it = _pad(lib)
    qm, qi = _pad([BASE])
    one = EntropyIndex(mz, it, prec).search(PREC, qm[0], qi[0])
    many = EntropyIndex(mz, it, prec, chunk=2).search(PREC, qm[0], qi[0])
    for key in ("open", "hybrid"):
        assert one[key].shape == (5,)
        np.testing.assert_allclose(one[key], many[key], atol=1e-6)
    assert one["open"][[1, 4]] == pytest.approx([1.0, 1.0], abs=1e-5)
    assert one["open"][2] == 0.0


def test_top_rows_respects_mask_order_and_drops_zeros():
    s = np.array([0.9, 0.1, 0.8, 0.0, 0.5], np.float32)
    allowed = np.array([False, True, True, True, True])
    np.testing.assert_array_equal(top_rows(s, allowed, 3), [2, 4, 1])
    np.testing.assert_array_equal(top_rows(s, allowed, 10), [2, 4, 1])
    assert len(top_rows(s, np.zeros(5, bool), 2)) == 0


def test_empty_query_scores_zero():
    mz, it = _pad([BASE])
    s = EntropyIndex(mz, it, np.array([PREC])).search(PREC, np.zeros(8, np.float32), np.zeros(8, np.float32))
    assert (s["open"] == 0).all() and (s["hybrid"] == 0).all()
