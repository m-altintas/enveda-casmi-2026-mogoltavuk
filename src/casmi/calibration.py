"""Leaderboard-calibrated CV: reweight holdout molecules so CV scores match public-LB probes.

The holdout answers are far better documented than the test answers (a documentation-only order
scores 0.31 on holdout, 0.110 on the public LB). Each holdout molecule gets a weight
exp(-beta * x), where x is its answer's documentation level (see `documentation_level`), and a share `zero_share` of the test is assumed unreachable (class 3: every system
scores 0 there). beta and zero_share are fitted on a few LB probes; the fitted CV must then
predict LB results it was not fitted on before it is trusted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Calibration:
    beta: float
    zero_share: float
    s1_share: float
    sse: float = 0.0


def documentation_level(doc_rank: np.ndarray) -> np.ndarray:
    """-log(rank) of the answer when its PubChem window is sorted by documentation (rank 1 = most
    documented). Answers outside the window (NaN rank) get the lowest level seen."""
    level = -np.log(np.asarray(doc_rank, dtype=float))
    floor = np.nanmin(level) if np.isfinite(level).any() else 0.0
    return np.where(np.isfinite(level), level, floor)


def tilt_weights(x: np.ndarray, beta: float) -> np.ndarray:
    """Weights exp(-beta * x), normalised to mean 1. x is the answer's documentation level
    (higher = better documented), so beta > 0 shifts weight to poorly documented, test-like
    molecules; beta = 0 is the plain CV."""
    if beta < 0:
        raise ValueError("beta must be >= 0")
    x = np.asarray(x, dtype=float)
    w = np.exp(-beta * (x - x.min()))
    return w / w.mean()


def predict(rr_s1: np.ndarray, rr_s2: np.ndarray, w: np.ndarray, s1_share: float, zero_share: float) -> float:
    """Expected test MRR: weighted class-1/class-2 mix of per-molecule reciprocal ranks, with a
    `zero_share` of molecules that no candidate-retrieval system can score."""
    rr_s1, rr_s2, w = (np.asarray(a, dtype=float) for a in (rr_s1, rr_s2, w))
    if not (rr_s1.shape == rr_s2.shape == w.shape):
        raise ValueError(f"shape mismatch: {rr_s1.shape}, {rr_s2.shape}, {w.shape}")
    mix = s1_share * rr_s1 + (1.0 - s1_share) * rr_s2
    return float((1.0 - zero_share) * np.average(mix, weights=w))


def fit(systems: dict[str, tuple[np.ndarray, np.ndarray]], targets: dict[str, float], x: np.ndarray,
        s1_share: float, betas: np.ndarray, zero_shares: np.ndarray) -> Calibration:
    """Grid search for (beta, zero_share) minimising squared error to the LB `targets`.

    `systems` maps a name to per-molecule reciprocal ranks (S1, S2); only systems named in
    `targets` are used for fitting."""
    names = [n for n in targets]
    missing = [n for n in names if n not in systems]
    if missing:
        raise KeyError(f"no per-molecule scores for target systems {missing}")
    best = Calibration(beta=float("nan"), zero_share=float("nan"), s1_share=s1_share, sse=float("inf"))
    for beta in betas:
        w = tilt_weights(x, float(beta))
        base = {n: predict(*systems[n], w, s1_share, 0.0) for n in names}
        for z in zero_shares:
            sse = sum(((1.0 - z) * base[n] - targets[n]) ** 2 for n in names)
            if sse < best.sse:
                best = Calibration(beta=float(beta), zero_share=float(z), s1_share=s1_share, sse=float(sse))
    return best
