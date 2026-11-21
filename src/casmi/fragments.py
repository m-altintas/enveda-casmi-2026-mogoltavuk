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
    return fragment_masses_by_depth(smiles, (max_cuts,))[max_cuts]


def fragment_masses_by_depth(smiles: str, depths: tuple[int, ...]) -> dict[int, np.ndarray | None]:
    """fragment_masses for several cut depths from one enumeration (depth d = all masks from <= d cuts)."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None or mol.GetNumAtoms() > MAX_ATOMS or mol.GetNumAtoms() == 0:
        return {d: None for d in depths}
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
    limit = {d: (min(d, 2) if nb > MAX_BONDS_DEEP else d) for d in depths}
    first_depth: dict[int, int] = {}  # mask -> fewest cuts that produce it
    for r in range(max(limit.values()) + 1):
        for cuts in combinations(range(nb), r):
            for m in _components(n, adj, set(cuts)):
                first_depth.setdefault(m, r)
    out = {}
    for d in depths:
        masks = [m for m, r in first_depth.items() if r <= limit[d]]
        out[d] = np.unique(np.round(np.array([_mask_mass(m, atom_mass) for m in masks]), 6))
    return out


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


# Second-stage rerank (CV: scripts/eval_fragment_rerank.py; holdout fold-picked weights 0.2-0.3).
FRAG_TOP = 50
FRAG_WEIGHT = 0.3
FRAG_DEPTHS = (1, 2)
Spectrum = tuple  # (mz, intensity, precursor m/z, positive mode)


def structure_fragw(masses_by_depth: dict[int, np.ndarray | None], spectra: list[Spectrum],
                    ppm: float = PPM_TOL, h_shift: int = H_SHIFT) -> float:
    """Depth-weighted explained intensity share averaged over a molecule's spectra (NaN if none)."""
    depths = sorted(masses_by_depth)
    if not spectra or any(masses_by_depth[d] is None for d in depths):
        return float("nan")
    ions = {(d, pos): ion_masses(masses_by_depth[d], pos, h_shift) for d in depths for pos in (True, False)}
    w = np.array([depth_weighted_score(m, i, p, [ions[d, pos] for d in depths], ppm) for m, i, p, pos in spectra])
    return float(np.nanmean(w)) if np.isfinite(w).any() else float("nan")


def smiles_fragw(job: tuple[str, list[Spectrum]]) -> float:
    """structure_fragw for one SMILES (picklable entry point for a process pool)."""
    smiles, spectra = job
    try:
        return structure_fragw(fragment_masses_by_depth(smiles, FRAG_DEPTHS), spectra)
    except Exception:  # noqa: BLE001 - one odd structure must not stop inference; NaN counts as z = 0
        return float("nan")


def top_mask(molecule_id: np.ndarray, score: np.ndarray, top: int = FRAG_TOP) -> np.ndarray:
    """Rows among the `top` highest scores of their molecule (ties broken by row order)."""
    import pandas as pd

    s = pd.Series(np.asarray(score, dtype=np.float64))
    return (s.groupby(np.asarray(molecule_id)).rank(ascending=False, method="first") <= top).to_numpy()


def rerank(molecule_id: np.ndarray, score: np.ndarray, fragw: np.ndarray,
           weight: float = FRAG_WEIGHT, top: int = FRAG_TOP) -> np.ndarray:
    """New scores: each molecule's top rows reordered by z(score) + weight * z(fragw), above the rest.

    z-scores are taken within the molecule's top rows; a missing fragw counts as the mean (z = 0).
    Rows outside the top keep their score and order below the reranked block.
    """
    import pandas as pd

    score = np.asarray(score, dtype=np.float64)
    mask = top_mask(molecule_id, score, top)
    d = pd.DataFrame({"m": np.asarray(molecule_id)[mask], "s": score[mask], "f": np.asarray(fragw, np.float64)[mask]})

    def z(col: str) -> pd.Series:
        g = d.groupby("m")[col]
        return ((d[col] - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0.0)

    new = (z("s") + weight * z("f")).to_numpy()
    out = score.copy()
    out[mask] = score.max() + 1e3 + new
    return out
