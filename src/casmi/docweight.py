"""Importance weights that make CV answers look as (un)documented as real class-2 answers.

CV molecules have public spectra and so are far better documented in PubChem than structures
without spectra. Weighting each CV molecule by target_share(bin) / cv_share(bin) over
documentation bins (PubMed yes/no x substance-count bins) estimates the score on a population
with the target's documentation profile, e.g. COCONUT structures that have no spectra.
"""

from __future__ import annotations

import numpy as np

LSID_EDGES = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, np.inf)


def doc_bins(lsid: np.ndarray, lpmid: np.ndarray, edges: tuple = LSID_EDGES) -> np.ndarray:
    """Bin id: substance-count bin, doubled, plus 1 when the structure has PubMed articles."""
    s = np.clip(np.digitize(np.asarray(lsid, dtype=float), edges[1:-1]), 0, len(edges) - 2)
    return 2 * s + (np.asarray(lpmid, dtype=float) > 0)


def doc_weights(lsid: np.ndarray, lpmid: np.ndarray, target_lsid: np.ndarray, target_lpmid: np.ndarray,
                edges: tuple = LSID_EDGES, max_weight: float = 20.0) -> np.ndarray:
    """Per-molecule weights (mean 1) mapping the CV documentation profile onto the target's.

    Target bins with no CV molecule cannot be represented; their share is dropped and reported
    by `coverage`. Weights are capped at `max_weight` to bound the variance.
    """
    n_bins = 2 * (len(edges) - 1)
    cv = doc_bins(lsid, lpmid, edges)
    p_cv = np.bincount(cv, minlength=n_bins) / len(cv)
    p_t = np.bincount(doc_bins(target_lsid, target_lpmid, edges), minlength=n_bins) / len(target_lsid)
    ratio = np.divide(p_t, p_cv, out=np.zeros(n_bins), where=p_cv > 0)
    w = np.minimum(ratio[cv], max_weight)
    return w / w.mean()


def coverage(lsid: np.ndarray, lpmid: np.ndarray, target_lsid: np.ndarray, target_lpmid: np.ndarray,
             edges: tuple = LSID_EDGES) -> float:
    """Share of the target population that falls in bins the CV set has molecules in."""
    n_bins = 2 * (len(edges) - 1)
    seen = np.bincount(doc_bins(lsid, lpmid, edges), minlength=n_bins) > 0
    return float(seen[doc_bins(target_lsid, target_lpmid, edges)].mean())
