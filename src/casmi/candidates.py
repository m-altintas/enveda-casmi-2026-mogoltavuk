"""Candidate tables shared by CV and Kaggle inference: PubChem window + library cosine.

Library candidates carry the metric key `ik14c`; PubChem rows carry the raw InChIKey14. The two
are joined on the raw key (`raw_key` maps ik14c -> the raw key seen in train).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from casmi.pubchem import CandidateDB

PPM = 10.0
CAP = 5000


def pubchem_table(db: CandidateDB, masses: pd.Series, ppm: float = PPM, cap: int = CAP,
                  with_smiles: bool = False) -> pd.DataFrame:
    """The `cap` best-documented structures of each molecule's window (masses: id -> mass)."""
    cols = ["molecule_id", "ik14", "lsid", "lpmid", "pop", "mass_err_ppm", "np", "part", "row"] + (["pc_smiles"] if with_smiles else [])
    frames = []
    for mol, mass in masses.items():
        w = db.window(mass, ppm, with_smiles=False)
        if w.empty:
            continue
        w = w.sort_values(["lsid", "lpmid"], ascending=False, kind="stable").head(cap)
        if with_smiles and len(w):
            by_part = {p.name: p for p in db.parts}
            w = w.assign(pc_smiles=[by_part[p].smiles_of([r])[0] for p, r in zip(w["part"], w["row"])])
        frames.append(w.assign(molecule_id=mol, mass_err_ppm=(w["mass"] - mass) / mass * 1e6))
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols[:-1] if with_smiles else cols)
    for col in ("lsid", "lpmid", "mass_err_ppm"):
        out[col] = out[col].astype(np.float32)
    out["np"] = out["np"].astype(np.int16)
    out["pop"] = out["lsid"] + out["lpmid"]
    return out.reindex(columns=cols)


def merge_tables(pc: pd.DataFrame, lib: pd.DataFrame, raw_key: pd.Series) -> pd.DataFrame:
    """Outer join of PubChem rows and library scores (molecule_id, ik14c, smiles, cos).

    Rows are sorted by molecule; `pop` is 0 for library-only structures.
    """
    lib = lib.assign(ik14=lib["ik14c"].map(raw_key).fillna(lib["ik14c"]))
    lib = lib.groupby(["molecule_id", "ik14"], as_index=False).agg(
        cos=("cos", "max"), lib_key=("ik14c", "first"), lib_smiles=("smiles", "first")
    )
    t = pc.merge(lib, on=["molecule_id", "ik14"], how="outer")
    t["pop"] = t["pop"].fillna(0.0)
    return t.sort_values("molecule_id", kind="stable").reset_index(drop=True)
