"""Turn ranked candidate lists into a valid submission.csv frame."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from casmi.scoring import MAX_RANK


def fill_by_mass(
    ranked: Mapping[str, Sequence[str]],
    masses: Mapping[str, float],
    pool: pd.DataFrame,
    max_rank: int = MAX_RANK,
) -> dict[str, list[str]]:
    """Top up each list with the structures of `pool` (smiles, mass) closest in mass.

    A wrong guess costs nothing, so short lists are filled; the official metric also rejects a
    molecule with no guesses at all.
    """
    pool = pool.drop_duplicates("smiles").reset_index(drop=True)
    order = np.argsort(pool["mass"].to_numpy())
    sorted_mass = pool["mass"].to_numpy()[order]
    smiles = pool["smiles"].to_numpy()[order]
    out = {}
    for mol, guesses in ranked.items():
        result = list(guesses)[:max_rank]
        seen = set(result)
        centre = np.searchsorted(sorted_mass, masses.get(mol, np.nan)) if np.isfinite(masses.get(mol, np.nan)) else 0
        lo, hi = centre - 1, centre
        while len(result) < max_rank and (lo >= 0 or hi < len(smiles)):
            target = masses.get(mol, 0.0)
            take_hi = lo < 0 or (hi < len(smiles) and abs(sorted_mass[hi] - target) <= abs(sorted_mass[lo] - target))
            idx = hi if take_hi else lo
            if take_hi:
                hi += 1
            else:
                lo -= 1
            if smiles[idx] not in seen:
                result.append(smiles[idx])
                seen.add(smiles[idx])
        out[mol] = result
    return out


def to_frame(ranked: Mapping[str, Sequence[str]], molecule_ids: Sequence[str]) -> pd.DataFrame:
    """One row per molecule id, guesses joined by ';'. Raises on a missing or empty molecule."""
    empty = [m for m in molecule_ids if not ranked.get(m)]
    if empty:
        raise ValueError(f"No guesses for {len(empty)} molecules, e.g. {empty[:5]}")
    return pd.DataFrame({"molecule_id": list(molecule_ids), "smiles": [";".join(ranked[m]) for m in molecule_ids]})
