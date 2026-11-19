"""Fusing candidate evidence into one ranking, and fast rank evaluation on candidate tables.

A candidate table has one row per (molecule, structure) with columns `cos` (best library cosine,
NaN when the structure has no library spectrum), `pop` (documentation score), `tani` (similarity
to the predicted fingerprint, NaN when not computed) and `hit` (structure is the answer).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from casmi.scoring import MAX_RANK

PROTECT_BONUS = 1e6


@dataclass(frozen=True)
class FusionParams:
    """score = protect bonus (cos >= tau) + a*cos + w_pop*pop + w_fp*tani."""

    tau: float = 0.7
    a: float = 1.0
    w_pop: float = 0.1
    w_fp: float = 1.0


def fuse(t: pd.DataFrame, p: FusionParams) -> np.ndarray:
    cos = t["cos"].fillna(0.0).to_numpy(np.float64)
    tani = t["tani"].fillna(0.0).to_numpy(np.float64) if "tani" in t else 0.0
    protect = np.where(cos >= p.tau, PROTECT_BONUS + cos, 0.0)
    return protect + p.a * cos + p.w_pop * t["pop"].fillna(0.0).to_numpy(np.float64) + p.w_fp * tani


def expected_ranks(mol: np.ndarray, score: np.ndarray, hit: np.ndarray) -> pd.Series:
    """Expected rank (random tie-break) of each molecule's best-scoring answer; inf if absent.

    `mol` must be sorted (rows of one molecule contiguous).
    """
    if len(mol) and np.any(mol[1:] < mol[:-1]):
        raise ValueError("rows must be sorted by molecule")
    uniq, start = np.unique(mol, return_index=True)
    s_hit = np.maximum.reduceat(np.where(hit, score, -np.inf), start)
    per_row = np.repeat(s_hit, np.diff(np.append(start, len(mol))))
    greater = np.add.reduceat((score > per_row).astype(np.int64), start)
    ties = np.add.reduceat((score == per_row).astype(np.int64), start)
    rank = 1.0 + greater + (ties - 1) / 2.0
    return pd.Series(np.where(np.isfinite(s_hit), rank, np.inf), index=uniq)


def mrr_from_ranks(ranks: pd.Series, n_molecules: int) -> float:
    """MRR@25 over `n_molecules` (molecules missing from `ranks` count as 0)."""
    rr = np.where(ranks.to_numpy() <= MAX_RANK, 1.0 / ranks.to_numpy(), 0.0)
    return float(rr.sum() / n_molecules)
