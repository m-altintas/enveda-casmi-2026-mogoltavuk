"""Final-list layouts applied after scoring.

`pool_first` follows the public frozen core (docs/research/2026-11-22-frozen-core-gap.md): the
pool (structures with train-library spectra or in COCONUT) is listed first in score order, and the
best PubChem-only candidates are placed at fixed 1-based slots, so a well-documented PubChem
structure cannot push a pool structure out of rank 1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_SLOTS = (2, 4, 6, 8, 10)


def pool_mask(lib_key: pd.Series, np_bits: pd.Series) -> np.ndarray:
    """Pool membership: a train-library structure, or a COCONUT structure (np bit 1)."""
    bits = pd.to_numeric(np_bits, errors="coerce").fillna(-1).astype(int)
    return (lib_key.notna() | ((bits >= 0) & ((bits & 1) > 0))).to_numpy()


def pool_first(molecule_id: np.ndarray, score: np.ndarray, pool: np.ndarray,
               slots: tuple[int, ...] = DEFAULT_SLOTS) -> np.ndarray:
    """New scores (higher = better) that realise the pool-first layout within each molecule.

    Pool rows keep their score order; PubChem-only rows keep theirs and take the 1-based `slots`
    while any remain; once one list runs out the other fills the remaining positions."""
    molecule_id, score, pool = np.asarray(molecule_id), np.asarray(score, float), np.asarray(pool, bool)
    out = np.empty(len(score))
    slot_set = set(slots)
    for idx in pd.Series(np.arange(len(score))).groupby(molecule_id, sort=False).indices.values():
        p = idx[pool[idx]][np.argsort(-score[idx[pool[idx]]], kind="stable")].tolist()
        q = idx[~pool[idx]][np.argsort(-score[idx[~pool[idx]]], kind="stable")].tolist()
        order: list[int] = []
        while p or q:
            pos = len(order) + 1
            take_q = (pos in slot_set and q) or not p
            order.append(q.pop(0) if take_q else p.pop(0))
        out[np.asarray(order)] = len(idx) - np.arange(len(idx))
    return out
