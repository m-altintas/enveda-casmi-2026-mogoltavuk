"""Local MRR@25 that matches the leaderboard metric.

Canonicalization is delegated to the vendored official metric, so a structure counts as correct
here exactly when it would on Kaggle. Guesses are cleaned the same way (stripped, empties
dropped before ranks are counted) and a truth string may hold several comma-separated accepted
answers. The InChIKey14 cache is shared across calls, which matters when the same candidates
are scored for many CV runs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache

import pandas as pd

from casmi import official_metric

MAX_RANK = 25
# Placeholder for an empty guess list in the official cross-check: parses, matches nothing real.
_NO_GUESS = "[Xe]"

RankedLists = Mapping[str, Sequence[str]]
Truth = Mapping[str, str]


@lru_cache(maxsize=1_000_000)
def ik14_of(smiles: str) -> str | None:
    """Tautomer-canonical, stereo-free InChIKey14 as the leaderboard computes it.

    The first call imports RDKit (and on Kaggle may install it from the bundled wheel).
    """
    official_metric.install_dependencies()
    return official_metric.canonicalize_smiles_to_ik14(smiles)


def clean_guesses(guesses: Sequence[str]) -> list[str]:
    """Strip whitespace and drop empty guesses, as the official metric does before ranking."""
    return [g.strip() for g in guesses if isinstance(g, str) and g.strip()]


def _answer_keys(mol: str, answer: str) -> set[str]:
    keys = {k for k in map(ik14_of, (s for s in answer.split(",") if s)) if k}
    if not keys:
        raise ValueError(f"Answer SMILES for {mol} cannot be parsed: {answer!r}")
    return keys


def _first_hit(guesses: Sequence[str], accepted: set[str]) -> float:
    for rank, guess in enumerate(guesses, 1):
        if ik14_of(guess) in accepted:
            return 1.0 / rank
    return 0.0


def reciprocal_ranks(ranked: RankedLists, truth: Truth, max_rank: int = MAX_RANK) -> pd.Series:
    """Per-molecule reciprocal rank (0 for a miss or a molecule with no guesses)."""
    if not truth:
        raise ValueError("Empty truth: nothing to score")
    unknown = set(ranked) - set(truth)
    if unknown:
        raise ValueError(f"Guesses for molecules not in truth: {sorted(unknown)[:5]}")
    cleaned = {mol: clean_guesses(guesses) for mol, guesses in ranked.items()}
    too_long = [mol for mol, guesses in cleaned.items() if len(guesses) > max_rank]
    if too_long:
        raise ValueError(f"More than {max_rank} guesses for {too_long[:5]}")
    scores: dict[str, float] = {
        mol: _first_hit(cleaned.get(mol, []), _answer_keys(mol, answer)) for mol, answer in truth.items()
    }
    return pd.Series(scores, dtype=float)


def mrr(ranked: RankedLists, truth: Truth, max_rank: int = MAX_RANK) -> float:
    """Mean reciprocal rank over every molecule in `truth`."""
    return float(reciprocal_ranks(ranked, truth, max_rank).mean())


def official_mrr(ranked: RankedLists, truth: Truth, max_rank: int = MAX_RANK) -> float:
    """Score through the unmodified Kaggle metric (slow; used to cross-check the fast path)."""
    solution = pd.DataFrame({"molecule_id": list(truth), "smiles": list(truth.values())})
    submission = pd.DataFrame(
        {
            "molecule_id": list(truth),
            "smiles": [";".join(clean_guesses(ranked.get(mol, ()))) or _NO_GUESS for mol in truth],
        }
    )
    return official_metric.score(solution, submission, "molecule_id", max_rank=max_rank)
