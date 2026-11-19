"""Summaries of per-molecule reciprocal ranks, with a bootstrap interval for the MRR."""

from __future__ import annotations

import numpy as np
import pandas as pd


def summarize(rr: pd.Series, n_boot: int = 1000, seed: int = 0) -> dict[str, float]:
    """MRR with a 95% percentile bootstrap interval, top-1 rate and recall@25."""
    values = rr.to_numpy(dtype=float)
    if len(values) == 0:
        raise ValueError("No reciprocal ranks to summarize")
    rng = np.random.default_rng(seed)
    boot = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return {
        "n": int(len(values)),
        "mrr": float(values.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "top1": float((values == 1.0).mean()),
        "recall25": float((values > 0).mean()),
    }
