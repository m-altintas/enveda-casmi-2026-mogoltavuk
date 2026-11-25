"""Engine 2 ranker rows from channel records, shared by the CV scripts and the Kaggle kernel.

The pool is abo-v2-pool (train ∪ COCONUT) addressed by metric key. Records come from
engine.compute_channels with pool indices replaced by keys (`keyed`); fragments use the engine's own
pv.frag_masses_safe on pool SMILES.
"""

from multiprocessing import Pool as MPool
from pathlib import Path

import numpy as np
import pandas as pd

from . import engine as E
from . import pv

BLOCKS = ["base", "mass", "libx", "anapol", "fragx"]


class PoolByKey:
    """abo-v2-pool fingerprints, masses and SMILES by metric key (the engine's POOL interface)."""

    def __init__(self, pool_dir: Path) -> None:
        meta = pd.read_parquet(pool_dir / "pool_meta.parquet", columns=["key", "smiles", "mass", "src"])
        self.fp = np.load(pool_dir / "pool_fp.npy", mmap_mode="r")
        self.nbits = int(len(np.load(pool_dir / "fp_bits.npy")))
        self.mass = meta["mass"].to_numpy()
        self.smiles = meta["smiles"].to_numpy(dtype=object)
        self.keys = meta["key"].to_numpy(dtype=object)
        self.src = meta["src"].to_numpy()
        self.k2i = pd.Series(np.arange(len(meta)), index=self.keys)

    def engine_pool(self, keep: np.ndarray | None = None) -> dict:
        """engine.POOL dict, optionally restricted to the rows in `keep` (mass order is kept)."""
        if keep is None:
            return dict(fp=self.fp, mass=self.mass, keys=self.keys, smiles=self.smiles, src=self.src, k2i=self.k2i)
        idx = np.flatnonzero(keep)
        keys = self.keys[idx]
        return dict(fp=self.fp[idx], mass=self.mass[idx], keys=keys, smiles=self.smiles[idx], src=self.src[idx],
                    k2i=pd.Series(np.arange(len(idx)), index=keys))

    def idx(self, keys) -> np.ndarray:
        return self.k2i.reindex(list(keys)).to_numpy(dtype=np.int64)

    def bits(self, keys) -> np.ndarray:
        return np.unpackbits(np.asarray(self.fp[self.idx(keys)]), axis=1)[:, : self.nbits]


def keyed(rec: dict, P: dict) -> dict:
    """A compute_channels record with pool indices replaced by metric keys."""
    out = {k: v for k, v in rec.items() if k not in ("cand", "ana", "anapol")}
    out["cand_key"] = P["keys"][rec["cand"]]
    for name in ("ana", "anapol"):
        out[name] = [(P["keys"][p], s) for p, s in rec.get(name, [])]
    return out


def fragment_masses(keys, P: PoolByKey, workers: int) -> dict:
    """pv.frag_masses_safe of each key's pool SMILES."""
    keys = sorted(keys)
    with MPool(workers) as mp:
        res = mp.map(pv.frag_masses_safe, list(P.smiles[P.idx(keys)]), chunksize=16)
    return dict(zip(keys, res))


def frag_channels(r: dict, fmap: dict) -> None:
    """engine.compute_frag for one record, with fragment masses looked up by key (in place)."""
    peaks = []
    for a_, b_ in r["specs"]:
        m2, i2 = pv._clean(a_, b_, E.CFG.INT_FLOOR, E.CFG.MAX_PEAKS, 1.0, False)
        peaks.append((np.asarray(m2, float), np.asarray(i2, float)))
    n = len(r["cand_key"])
    F1 = np.zeros((n, max(len(peaks), 1)), np.float32)
    F2, F3 = np.zeros_like(F1), np.zeros_like(F1)
    for j, c in enumerate(r["cand_key"]):
        fm = fmap[c]
        for k, (x, y) in enumerate(peaks):
            F1[j, k] = pv.explain_score(fm, x, y, mode=r["mode"], tol=E.CFG.MZ_TOL)
            F2[j, k] = pv.explain_score_adduct(fm, x, y, r["adducts"][k], tol=E.CFG.MZ_TOL)
            F3[j, k] = pv.explain_score(fm, x, y, mode=r["modes"][k], tol=E.CFG.MZ_TOL)
    r["frag"], r["frag_ad"], r["frag_mean"], r["frag_pol"] = F1.max(1), F2.max(1), F3.mean(1), F3.max(1)


def molecule_rows(r: dict, P: PoolByKey, zlog) -> tuple[np.ndarray, np.ndarray]:
    """(Xpv, Xours) for one record, as engine.score_molecules builds them."""
    E.POOL = {"fp": P.fp, "mass": P.mass}
    rr = dict(r, cand=P.idx(r["cand_key"]), zlog=zlog,
              ana=[(int(P.k2i[k]), s) for k, s in r["ana"]], anapol=[(int(P.k2i[k]), s) for k, s in r["anapol"]])
    cfp = P.bits(r["cand_key"])
    E.pool_fps = lambda idx: np.unpackbits(np.asarray(P.fp[np.asarray(idx, np.int64)]), axis=1)[:, : P.nbits]
    xpv = E.blk_base(rr, cfp)
    xours = np.hstack([E.BLOCKS[b](dict(rr, zlog=None), cfp) for b in BLOCKS])
    return xpv.astype(np.float32), xours.astype(np.float32)
