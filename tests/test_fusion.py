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
