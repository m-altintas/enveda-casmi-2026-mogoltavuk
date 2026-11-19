"""Masses: exact mass of a structure and neutral mass from (precursor m/z, adduct)."""

from __future__ import annotations

import math

import numpy as np

PROTON = 1.007276
H2O = 18.010565
# Ion m/z = M * n_mol + shift (all singly charged). Covers the ten test adducts plus common
# train-only ones that a library may still hold.
ADDUCT_SHIFTS: dict[str, tuple[int, float]] = {
    "[M+H]+": (1, PROTON),
    "[M+NH4]+": (1, 18.033823),
    "[M+Na]+": (1, 22.989221),
    "[M+K]+": (1, 38.963158),
    "[M-H2O+H]+": (1, PROTON - H2O),
    "[M-2H2O+H]+": (1, PROTON - 2 * H2O),
    "[M]+": (1, -0.000549),
    "[2M+H]+": (2, PROTON),
    "[2M+Na]+": (2, 22.989221),
    "[M-H]-": (1, -PROTON),
    "[M-H2O-H]-": (1, -PROTON - H2O),
    "[M+CH2O2-H]-": (1, 44.998203),
    "[M+Cl]-": (1, 34.969401),
    "[2M-H]-": (2, -PROTON),
}


def exact_mass(smiles: str) -> float:
    """Monoisotopic mass of the neutral structure, NaN if RDKit cannot parse it.

    RDKit is imported here, not at module level: the Kaggle image lacks it and inference only
    needs `neutral_mass`.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return ExactMolWt(mol) if mol is not None else math.nan


def neutral_mass(precursor_mz: float, adduct: str) -> float:
    """Neutral monoisotopic mass M implied by the precursor and adduct; NaN if unknown."""
    if adduct not in ADDUCT_SHIFTS:
        return math.nan
    n_mol, shift = ADDUCT_SHIFTS[adduct]
    return (precursor_mz - shift) / n_mol


def ppm_window(mass: float, ppm: float) -> tuple[float, float]:
    delta = mass * ppm * 1e-6
    return mass - delta, mass + delta


def in_any_window(values: np.ndarray, centers: np.ndarray, ppm: float) -> np.ndarray:
    """Mask of `values` lying within `ppm` (relative to the value) of any finite centre."""
    centers = np.sort(centers[np.isfinite(centers)])
    if len(centers) == 0:
        return np.zeros(len(values), dtype=bool)
    idx = np.clip(np.searchsorted(centers, values), 1, max(len(centers) - 1, 1))
    nearest = np.abs(values - centers[np.minimum(idx, len(centers) - 1)])
    nearest = np.minimum(nearest, np.abs(values - centers[idx - 1]))
    return nearest <= values * ppm * 1e-6
