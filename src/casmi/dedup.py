"""Spectral near-duplicates of query spectra (re-hosted copies across libraries).

GNPS, MoNA and MassBank re-host each other's spectra after different processing, so copies rarely
keep identical metadata. Independent measurements of the np-examples structures never exceed a
cosine of 0.99 against the other libraries, which sets the default threshold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from casmi.peaks import binned_matrix, cosine_matrix
from casmi.splits import KEY, Split

COPY_THRESHOLD = 0.99


def find_spectral_copies(
    meta: pd.DataFrame, split: Split, mz: np.ndarray, it: np.ndarray, threshold: float = COPY_THRESHOLD
) -> np.ndarray:
    """Sorted row ids of non-query spectra of a query structure with cosine >= threshold to a query."""
    keys = meta[KEY].to_numpy()
    query_set = set(split.query_rows.tolist())
    q_by_key = pd.Series(split.query_rows).groupby(keys[split.query_rows]).apply(np.asarray)
    same = np.flatnonzero(meta[KEY].isin(split.query_keys).to_numpy())
    cand_by_key = pd.Series(same).groupby(keys[same]).apply(np.asarray)
    copies = []
    for key, q_rows in q_by_key.items():
        cand = np.array([r for r in cand_by_key.get(key, []) if r not in query_set], dtype=np.int64)
        if len(cand) == 0:
            continue
        sim = cosine_matrix(binned_matrix(mz[q_rows], it[q_rows]), binned_matrix(mz[cand], it[cand]))
        copies.append(cand[sim.max(axis=0) >= threshold])
    return np.sort(np.concatenate(copies)) if copies else np.array([], dtype=np.int64)
