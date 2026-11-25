import numpy as np
import pandas as pd
import pytest

from casmi.entropy_features import analog_lists, library_features, weighted_tanimoto


def _cache(rows):
    return pd.DataFrame(rows, columns=["q_row", "ref_row", "open", "hybrid"])


def test_library_features_max_hybrid_and_mean_over_all_spectra():
    # molecule m has 3 spectra (rows 0, 1, 2); structure A matched by spectra 0 and 1, B only by 0
    cache = _cache([(0, 10, 0.9, 0.95), (0, 11, 0.5, 0.6), (1, 10, 0.7, 0.7), (1, 12, 0.2, 0.9), (0, 13, 0.4, 0.4)])
    q_mol = pd.Series({0: "m", 1: "m", 2: "m"})
    ref_key = pd.Series({10: "A", 11: "A", 12: "B", 13: "B"})
    f = library_features(cache, q_mol, ref_key).set_index("key")
    assert f.loc["A", "ent_max"] == pytest.approx(0.9)
    assert f.loc["A", "ent_hyb"] == pytest.approx(0.95)
    assert f.loc["A", "ent_mean"] == pytest.approx((0.9 + 0.7 + 0.0) / 3)
    assert f.loc["B", "ent_max"] == pytest.approx(0.4)
    assert f.loc["B", "ent_hyb"] == pytest.approx(0.9)
    assert f.loc["B", "ent_mean"] == pytest.approx((0.4 + 0.2) / 3)
    assert set(f["molecule_id"]) == {"m"}


def test_analog_lists_best_per_structure_top_n():
    cache = _cache([(0, 10, 0.3, 0.8), (1, 11, 0.2, 0.9), (0, 12, 0.5, 0.5), (0, 13, 0.1, 0.1), (5, 13, 0.6, 0.7)])
    q_mol = pd.Series({0: "m", 1: "m", 5: "n"})
    ref_key = pd.Series({10: "A", 11: "A", 12: "B", 13: "C"})
    a = analog_lists(cache, q_mol, ref_key, n=2, score="hybrid")
    m = a[a["molecule_id"] == "m"]
    assert m["key"].tolist() == ["A", "B"]
    assert m["sim"].tolist() == pytest.approx([0.9, 0.5])
    assert a[a["molecule_id"] == "n"]["key"].tolist() == ["C"]


def test_weighted_tanimoto_powers_and_empty():
    cand = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], np.uint8)
    ana = np.array([[1, 1, 0, 0], [0, 0, 1, 0]], np.uint8)
    sims = np.array([0.5, 1.0])
    mx, w = weighted_tanimoto(cand, ana, sims, powers=(3, 6))
    assert mx.tolist() == pytest.approx([1.0, 0.5])
    w3 = (1.0 * 0.125 + 0.0 * 1.0) / 1.125
    assert w[3][0] == pytest.approx(w3)
    assert w[6][1] == pytest.approx((0.0 * 0.5 ** 6 + 0.5 * 1.0) / (0.5 ** 6 + 1.0))
    mx0, w0 = weighted_tanimoto(cand, np.zeros((0, 4), np.uint8), np.zeros(0), powers=(3,))
    assert np.isnan(mx0).all() and np.isnan(w0[3]).all()
