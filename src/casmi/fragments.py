"""In-silico fragmentation score in the spirit of MetFrag (Wolf et al. 2010, Ruttkies et al. 2016).

A candidate structure is broken by removing up to MAX_CUTS bonds of its heavy-atom graph; every
connected component that results is a fragment. One cut splits a chain, two cuts open a ring or
cut out a middle piece. A fragment ion is the fragment's neutral mass (heavy atoms plus their
implicit hydrogens) with a charge carrier and a hydrogen shift of -H_SHIFT..+H_SHIFT, which
stands in for the hydrogen rearrangements that plain bond cleavage cannot produce.

A spectrum is scored by the share of its fragment-peak intensity (sqrt-scaled, precursor region
excluded) that some fragment ion explains within tolerance. Within one molecule the candidates
are isomers of the same mass, so the score compares how well each structure accounts for the
observed peaks.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from casmi.chem import PROTON

H_MASS = 1.007825032
MAX_CUTS = 2
H_SHIFT = 2
PPM_TOL = 15.0
ABS_TOL = 0.003  # Da floor for low m/z
PRECURSOR_GAP = 1.5  # peaks within this of the precursor (and above) carry no fragment signal
MAX_ATOMS = 80  # larger structures are skipped (None)
MAX_BONDS_DEEP = 45  # above this, at most two cuts (three-cut enumeration grows cubically)


def fragment_masses(smiles: str, max_cuts: int = MAX_CUTS) -> np.ndarray | None:
    """Sorted unique neutral masses of all fragments from <= max_cuts bond removals.

    None when RDKit cannot parse the SMILES or the structure is too large.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None or mol.GetNumAtoms() > MAX_ATOMS or mol.GetNumAtoms() == 0:
        return None
    n = mol.GetNumAtoms()
    table = Chem.GetPeriodicTable()
    atom_mass = np.array([table.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * H_MASS
                          for a in mol.GetAtoms()])
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    adj = [[] for _ in range(n)]
    for k, (i, j) in enumerate(bonds):
        adj[i].append((j, k))
        adj[j].append((i, k))
    nb = len(bonds)
    if nb > MAX_BONDS_DEEP:
        max_cuts = min(max_cuts, 2)
    masks: set[int] = set()
    for r in range(max_cuts + 1):
        for cuts in combinations(range(nb), r):
            masks.update(_components(n, adj, set(cuts)))
    weights = np.array([_mask_mass(m, atom_mass) for m in masks])
    return np.unique(np.round(weights, 6))


def _components(n: int, adj: list, removed: set[int]) -> list[int]:
    """Connected components (as atom bitmasks) of the graph without the `removed` bonds."""
    seen = 0
    out = []
    for start in range(n):
        if seen >> start & 1:
            continue
        mask, stack = 1 << start, [start]
        while stack:
            i = stack.pop()
            for j, k in adj[i]:
                if k not in removed and not (mask >> j & 1):
                    mask |= 1 << j
                    stack.append(j)
        seen |= mask
        out.append(mask)
    return out


def _mask_mass(mask: int, atom_mass: np.ndarray) -> float:
    total, i = 0.0, 0
    while mask:
        if mask & 1:
            total += atom_mass[i]
        mask >>= 1
        i += 1
    return total


def ion_masses(neutral: np.ndarray, positive: bool, h_shift: int = H_SHIFT) -> np.ndarray:
    """Sorted fragment ion m/z: neutral +/- proton with -h_shift..+h_shift hydrogen shifts."""
    carrier = PROTON if positive else -PROTON
    shifts = np.arange(-h_shift, h_shift + 1) * H_MASS
    return np.sort((neutral[:, None] + carrier + shifts[None, :]).ravel())


def explained(peak_mz: np.ndarray, ions: np.ndarray, ppm: float = PPM_TOL) -> np.ndarray:
    """Boolean mask: which peaks lie within tolerance of some ion m/z (ions sorted)."""
    if len(ions) == 0 or len(peak_mz) == 0:
        return np.zeros(len(peak_mz), dtype=bool)
    tol = np.maximum(peak_mz * ppm * 1e-6, ABS_TOL)
    pos = np.searchsorted(ions, peak_mz)
    left = np.abs(peak_mz - ions[np.clip(pos - 1, 0, len(ions) - 1)])
    right = np.abs(ions[np.clip(pos, 0, len(ions) - 1)] - peak_mz)
    return np.minimum(left, right) <= tol


def fragment_peaks(mz: np.ndarray, intensity: np.ndarray, precursor_mz: float) -> tuple[np.ndarray, np.ndarray]:
    """Fragment peaks (precursor region removed) and their sqrt-intensity weights."""
    keep = (intensity > 0) & (mz < precursor_mz - PRECURSOR_GAP)
    return mz[keep].astype(np.float64), np.sqrt(intensity[keep].astype(np.float64))


def spectrum_score(mz: np.ndarray, intensity: np.ndarray, precursor_mz: float,
                   ions: np.ndarray, ppm: float = PPM_TOL) -> tuple[float, float]:
    """(intensity share, peak share) of fragment peaks explained; NaN when no fragment peaks."""
    mz, w = fragment_peaks(mz, intensity, precursor_mz)
    if len(mz) == 0:
        return float("nan"), float("nan")
    hit = explained(mz, ions, ppm)
    return float(w[hit].sum() / w.sum()), float(hit.mean())


def depth_weighted_score(mz: np.ndarray, intensity: np.ndarray, precursor_mz: float,
                         ions_by_depth: list[np.ndarray], ppm: float = PPM_TOL) -> float:
    """Explained intensity share where a peak first explained at cut depth d counts 1/d.

    Fragments that need fewer bond cuts are more plausible, as in MetFrag's bond-energy penalty.
    ions_by_depth[d - 1] holds the ions reachable with at most d cuts.
    """
    mz, w = fragment_peaks(mz, intensity, precursor_mz)
    if len(mz) == 0:
        return float("nan")
    credit = np.zeros(len(mz))
    for d, ions in enumerate(ions_by_depth, start=1):
        hit = explained(mz, ions, ppm) & (credit == 0)
        credit[hit] = 1.0 / d
    return float((w * credit).sum() / w.sum())
