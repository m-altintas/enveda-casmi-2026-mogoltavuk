import numpy as np
import pandas as pd
import pytest

from casmi.fusion import FusionParams, expected_ranks, fuse, mrr_from_ranks


def test_fuse_protects_confident_library_hits():
    t = pd.DataFrame({"cos": [0.9, np.nan, 0.5], "pop": [0.0, 50.0, 1.0], "tani": [0.1, 0.9, np.nan]})
    s = fuse(t, FusionParams(tau=0.8, a=1.0, w_pop=0.1, w_fp=1.0))
    assert s[0] > s[1] > s[2]
    s = fuse(t.drop(columns="tani"), FusionParams(tau=0.95, w_pop=0.1))
    assert s[1] > s[0] > s[2]  # nothing protected: 5.0 > 0.9 > 0.6


def test_expected_ranks_with_ties_and_missing_answers():
    mol = np.array(["a", "a", "a", "b", "b", "c"])
    score = np.array([3.0, 2.0, 2.0, 1.0, 5.0, 1.0])
    hit = np.array([False, True, False, True, False, False])
    r = expected_ranks(mol, score, hit)
    assert r["a"] == 2.5 and r["b"] == 2.0 and np.isinf(r["c"])
    assert mrr_from_ranks(r, n_molecules=4) == pytest.approx((1 / 2.5 + 1 / 2) / 4)


def test_expected_ranks_requires_sorted_molecules():
    with pytest.raises(ValueError):
        expected_ranks(np.array(["b", "a"]), np.zeros(2), np.zeros(2, dtype=bool))


def test_library_gate_moves_only_best_strong_match():
    t = pd.DataFrame({"molecule_id": ["a", "a", "a", "b", "b"],
                      "cos": [0.95, 0.92, np.nan, 0.5, np.nan]})
    score = np.array([0.0, 0.0, 9.0, 0.0, 9.0])
    from casmi.fusion import library_gate
    top = library_gate(t, score, tau=0.9)
    assert top[0] > top[2] > top[1]  # best match first, second match keeps its ranker score
    assert top[4] > top[3]  # molecule b: no strong match, untouched
    both = library_gate(t, score, tau=0.9, top_only=False)
    assert both[0] > both[1] > both[2]


def test_library_gate_keeps_one_row_on_cosine_ties():
    from casmi.fusion import library_gate
    t = pd.DataFrame({"molecule_id": ["a", "a"], "cos": [0.95, 0.95]})
    out = library_gate(t, np.zeros(2), tau=0.9)
    assert (out > 1e5).sum() == 1
