"""Baseline: mass-filtered spectral library search.

For each query molecule: candidates are reference structures whose exact mass lies within `ppm`
of the molecule's neutral mass. A candidate scores the best cosine between any of the molecule's
spectra and any of its reference spectra in the same ionization mode. Structures absent from the
reference can never be returned, so this method alone scores ~0 on novelty classes 2 and 3.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from casmi.peaks import binned_matrix, cosine_matrix
from casmi.scoring import MAX_RANK


@dataclass
class LibrarySearch:
    """`ref` columns: ik14c, smiles, mass (exact structure mass), ionization_mode."""

    ref: pd.DataFrame
    ref_mz: np.ndarray
    ref_int: np.ndarray
    ppm: float = 10.0
    exclude: frozenset[str] = field(default_factory=frozenset)
    max_rank: int = MAX_RANK

    def __post_init__(self) -> None:
        keep = ~self.ref["ik14c"].isin(self.exclude).to_numpy()
        self.ref = self.ref.loc[keep].reset_index(drop=True)
        self._x = binned_matrix(self.ref_mz[keep], self.ref_int[keep])
        order = np.argsort(self.ref["mass"].to_numpy(), kind="stable")
        self._order = order
        self._sorted_mass = self.ref["mass"].to_numpy()[order]

    def _candidates(self, mass: float) -> np.ndarray:
        delta = mass * self.ppm * 1e-6
        lo = np.searchsorted(self._sorted_mass, mass - delta, side="left")
        hi = np.searchsorted(self._sorted_mass, mass + delta, side="right")
        return self._order[lo:hi]

    def _score_molecule(self, q: pd.DataFrame, qx) -> pd.Series:
        """Best same-mode cosine per candidate structure (index ik14c, sorted by key)."""
        mass = float(np.nanmedian(q["mass"].to_numpy()))
        rows = self._candidates(mass) if np.isfinite(mass) else np.array([], dtype=int)
        if len(rows) == 0:
            return pd.Series(dtype=np.float32, name="cos")
        sim = cosine_matrix(qx, self._x[rows])
        same_mode = q["ionization_mode"].to_numpy()[:, None] == self.ref["ionization_mode"].to_numpy()[rows][None, :]
        best = np.where(same_mode, sim, 0.0).max(axis=0)
        scores = pd.DataFrame({"ik14c": self.ref["ik14c"].to_numpy()[rows], "cos": best})
        return scores.groupby("ik14c", sort=True)["cos"].max()

    def _rank_molecule(self, q: pd.DataFrame, qx) -> list[str]:
        per_struct = self._score_molecule(q, qx)
        top = per_struct.sort_values(ascending=False, kind="stable").index[: self.max_rank]
        return self._smiles.loc[top].tolist()

    @property
    def _smiles(self) -> pd.Series:
        return self.ref.drop_duplicates("ik14c").set_index("ik14c")["smiles"]

    def score_table(self, queries: pd.DataFrame, q_mz: np.ndarray, q_int: np.ndarray) -> pd.DataFrame:
        """Every mass-matched candidate of every molecule with its cosine (no rank cut)."""
        qx = binned_matrix(q_mz, q_int)
        smiles = self._smiles
        frames = []
        for mol, idx in queries.groupby("molecule_id", sort=True).indices.items():
            s = self._score_molecule(queries.iloc[idx], qx[idx])
            frames.append(pd.DataFrame({"molecule_id": mol, "ik14c": s.index, "smiles": smiles.loc[s.index].to_numpy(),
                                        "cos": s.to_numpy()}))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["molecule_id", "ik14c", "smiles", "cos"])

    def rank(self, queries: pd.DataFrame, q_mz: np.ndarray, q_int: np.ndarray) -> dict[str, list[str]]:
        """`queries` columns: molecule_id, mass (neutral, per spectrum), ionization_mode."""
        qx = binned_matrix(q_mz, q_int)
        out: dict[str, list[str]] = {}
        for mol, idx in queries.groupby("molecule_id", sort=True).indices.items():
            out[mol] = self._rank_molecule(queries.iloc[idx], qx[idx])
        return out
