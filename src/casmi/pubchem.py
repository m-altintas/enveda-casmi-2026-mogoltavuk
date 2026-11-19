"""Offline PubChem candidate database (the mass-sorted tier of casmi26-pubchem-popularity-prior).

Three parts share one layout: the tier (`pc`, ~106 M structures) and two small supplements
(`delta_pc`, `growth_pc`). Masses are sorted per part, so a ppm window is two binary searches.
Documentation features are ln(1 + n) counts: `lsid` (PubChem substance records) and `lpmid`
(PubMed articles). SMILES are stereo-free and stored as a byte buffer plus offsets.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PARTS = ("pc", "delta_pc", "growth_pc")
_COLUMNS = ["ik14", "lsid", "lpmid", "mass", "np", "part", "row"]


@dataclass(frozen=True)
class _Part:
    name: str
    mass: np.ndarray
    ik14: np.ndarray
    lsid: np.ndarray
    lpmid: np.ndarray
    np_bits: np.ndarray | None  # 1 COCONUT, 2 LOTUS, 4 NPAtlas; None when not shipped
    smiles: np.ndarray | None
    off: np.ndarray | None

    def rows(self, lo: float, hi: float) -> np.ndarray:
        a = np.searchsorted(self.mass, lo, side="left")
        b = np.searchsorted(self.mass, hi, side="right")
        return np.arange(a, b)

    def smiles_of(self, rows: np.ndarray) -> list[str]:
        if self.smiles is None or self.off is None:
            raise FileNotFoundError(f"SMILES buffer of part {self.name!r} is not available")
        return [bytes(self.smiles[self.off[r] : self.off[r + 1]]).decode() for r in rows]


def _load_part(root: Path, name: str, smiles: bool) -> _Part:
    sub = root / "casmi26-pubchem-tier" if name == "pc" else root

    def opt(path: Path, wanted: bool = True) -> np.ndarray | None:
        return np.load(path, mmap_mode="r") if wanted and path.exists() else None

    return _Part(
        name=name,
        mass=np.load(sub / f"{name}_mass.npy", mmap_mode="r"),
        ik14=np.load(root / f"{name}_ik14.npy", mmap_mode="r"),
        lsid=np.load(root / f"{name}_lsid.npy", mmap_mode="r"),
        lpmid=np.load(root / f"{name}_lpmid.npy", mmap_mode="r"),
        # Tier only: the supplements' np files exist on Kaggle but were not used in CV, so
        # reading them there would shift the features away from what the ranker was trained on.
        np_bits=opt(root / f"{name}_np.npy", name == "pc"),
        smiles=opt(sub / f"{name}_smiles.npy", smiles),
        off=opt(sub / f"{name}_off.npy", smiles),
    )


@dataclass(frozen=True)
class CandidateDB:
    parts: tuple[_Part, ...]

    @classmethod
    def open(cls, root: str | Path, parts: tuple[str, ...] = PARTS, smiles: bool = True) -> CandidateDB:
        root = Path(root)
        if not root.is_dir():
            raise FileNotFoundError(f"PubChem prior directory not found: {root}")
        return cls(tuple(_load_part(root, p, smiles) for p in parts))

    def window(self, mass: float, ppm: float, with_smiles: bool = True) -> pd.DataFrame:
        """Unique structures (by InChIKey14) within `ppm` of `mass`; the best-documented row
        of each key is kept."""
        if not np.isfinite(mass):
            return pd.DataFrame(columns=_COLUMNS + (["smiles"] if with_smiles else []))
        delta = mass * ppm * 1e-6
        frames = []
        for part in self.parts:
            rows = part.rows(mass - delta, mass + delta)
            if len(rows) == 0:
                continue
            f = pd.DataFrame(
                {
                    "ik14": np.asarray(part.ik14[rows]).astype(str),
                    "lsid": np.asarray(part.lsid[rows], dtype=np.float32),
                    "lpmid": np.asarray(part.lpmid[rows], dtype=np.float32),
                    "mass": np.asarray(part.mass[rows], dtype=np.float64),
                    "np": np.asarray(part.np_bits[rows], dtype=np.int16) if part.np_bits is not None else -1,
                    "part": part.name,
                    "row": rows,
                }
            )
            frames.append(f)
        if not frames:
            return pd.DataFrame(columns=_COLUMNS + (["smiles"] if with_smiles else []))
        w = pd.concat(frames, ignore_index=True)
        w = w.sort_values(["ik14", "lsid", "lpmid"], ascending=[True, False, False], kind="stable")
        w = w.drop_duplicates("ik14").reset_index(drop=True)
        if with_smiles:
            by_part = {p.name: p for p in self.parts}
            smiles = pd.Series(index=w.index, dtype=object)
            for name, idx in w.groupby("part").indices.items():
                smiles.iloc[idx] = by_part[name].smiles_of(w["row"].to_numpy()[idx])
            w["smiles"] = smiles.to_numpy()
        return w
