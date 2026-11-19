import pandas as pd
import pytest

from casmi.evaluation import summarize


def test_summary_metrics():
    rr = pd.Series([1.0, 0.5, 0.0, 0.04])
    s = summarize(rr, n_boot=200, seed=0)
    assert s["n"] == 4
    assert s["mrr"] == pytest.approx(0.385)
    assert s["top1"] == pytest.approx(0.25)
    assert s["recall25"] == pytest.approx(0.75)
    assert s["ci_low"] <= s["mrr"] <= s["ci_high"]


def test_constant_scores_have_zero_width_interval():
    s = summarize(pd.Series([0.5] * 10), n_boot=100, seed=0)
    assert s["ci_low"] == s["ci_high"] == 0.5


def test_empty_series_raises():
    with pytest.raises(ValueError):
        summarize(pd.Series([], dtype=float))
