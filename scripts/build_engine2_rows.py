"""Engine 2 ranker rows (plan E5-E6) from the channel records, FPNet logits and MetFrag-lite fragments.

Inputs per split: results/e2ch_<split>_<scenario>.pkl (build_engine2_channels.py) and
results/fpnetz_<fpnet>_<split>.npz (score_candidates_fpnet.py --logits-only). Fragments use the engine's
own pv.frag_masses_safe on pool SMILES, cached by metric key in results/e2frag.pkl (the stored pool
fragment masses come from another fragmenter and differ).

Features, exactly as the engine scores a molecule (casmi.engine2.engine):
- Xpv: pv.rank_features (31 columns, with the FPNet logits), prvsiyan's ranker;
- Xours: blocks base (no FPNet) + mass + libx + anapol + fragx, the second ranker.
Writes results/e2rows_<split>.npz: Xpv, Xours, Y (candidate is the answer), S (0 = S1, 1 = S2),
mol, key (candidate metric key), blocks.
"""

import argparse
import logging
import pickle
import sys
import time
import types
from multiprocessing import Pool

import numpy as np
import pandas as pd

from casmi.data import ROOT

sys.modules.setdefault("pv_fp", types.SimpleNamespace(molecule_logits=lambda *a, **k: None))
from casmi.engine2 import engine as E  # noqa: E402
from casmi.engine2 import pv  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
POOL_DIR = ROOT / "data" / "external" / "abo-v2-pool"
BLOCKS = ["base", "mass", "libx", "anapol", "fragx"]
FRAG_CACHE = RESULTS / "e2frag.pkl"


class Pool710:
    """abo-v2-pool fingerprints and masses by metric key, the engine's POOL interface (keys -> index)."""

    def __init__(self) -> None:
        meta = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key", "smiles", "mass"])
        self.fp = np.load(POOL_DIR / "pool_fp.npy", mmap_mode="r")
        self.nbits = int(len(np.load(POOL_DIR / "fp_bits.npy")))
        self.mass = meta["mass"].to_numpy()
        self.smiles = meta["smiles"].to_numpy(dtype=object)
        self.k2i = pd.Series(np.arange(len(meta)), index=meta["key"].to_numpy())

    def idx(self, keys) -> np.ndarray:
        return self.k2i.reindex(list(keys)).to_numpy(dtype=np.int64)

    def bits(self, keys) -> np.ndarray:
        return np.unpackbits(np.asarray(self.fp[self.idx(keys)]), axis=1)[:, : self.nbits]


def fragments(keys: set, P: Pool710, workers: int) -> dict:
    cache = pickle.load(open(FRAG_CACHE, "rb")) if FRAG_CACHE.exists() else {}
    todo = sorted(k for k in keys if k not in cache)
    if todo:
        start = time.time()
        with Pool(workers) as mp:
            res = mp.map(pv.frag_masses_safe, list(P.smiles[P.idx(todo)]), chunksize=16)
        cache.update(zip(todo, res))
        pickle.dump(cache, open(FRAG_CACHE, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
        log.info("fragments: %d new structures (%.0fs), cache %d", len(todo), time.time() - start, len(cache))
    return cache


def frag_channels(r: dict, fmap: dict) -> None:
    """engine.compute_frag for one record, with fragment masses looked up by key."""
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


def molecule_rows(r: dict, P: Pool710, zlog) -> tuple[np.ndarray, np.ndarray]:
    """(Xpv, Xours) for one record, as engine.score_molecules builds them."""
    E.POOL = {"fp": P.fp, "mass": P.mass}
    rr = dict(r, cand=P.idx(r["cand_key"]), zlog=zlog,
              ana=[(int(P.k2i[k]), s) for k, s in r["ana"]], anapol=[(int(P.k2i[k]), s) for k, s in r["anapol"]])
    cfp = P.bits(r["cand_key"])
    E.pool_fps = lambda idx: np.unpackbits(np.asarray(P.fp[np.asarray(idx, np.int64)]), axis=1)[:, : P.nbits]
    xpv = E.blk_base(rr, cfp)
    xours = np.hstack([E.BLOCKS[b](dict(rr, zlog=None), cfp) for b in BLOCKS])
    return xpv.astype(np.float32), xours.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", nargs="+", default=["np_examples", "holdout_2000_s0", "sim3000_s1_k0",
                                                    "sim3000_s1_k1", "sim3000_s1_k2"])
    ap.add_argument("--fpnet", default="fpnetabo2", help="results/fpnetz_<fpnet>_<split>.npz")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    P = Pool710()
    for name in args.splits:
        start = time.time()
        recs = {s: [r for r in pickle.load(open(RESULTS / f"e2ch_{name}_{s}.pkl", "rb")) if len(r["cand_key"])]
                for s in ("S1", "S2")}
        zf = np.load(RESULTS / f"fpnetz_{args.fpnet}_{name}.npz")
        zmap = dict(zip(zf["keys"], zf["z"]))
        fmap = fragments({k for rs in recs.values() for r in rs for k in r["cand_key"]}, P, args.workers)
        out = {k: [] for k in ("Xpv", "Xours", "Y", "S", "mol", "key")}
        for s_flag, (scen, rs) in enumerate(recs.items()):
            for r in rs:
                frag_channels(r, fmap)
                xpv, xours = molecule_rows(r, P, zmap.get(r["mid"]))
                out["Xpv"].append(xpv); out["Xours"].append(xours)
                out["Y"].append(np.asarray(r["cand_key"] == r["mid"]))
                out["S"].append(np.full(len(xpv), s_flag, np.int8))
                out["mol"].append(np.full(len(xpv), r["mid"], dtype=object)); out["key"].append(np.asarray(r["cand_key"]))
        arrays = {k: np.concatenate(v) for k, v in out.items()}
        np.savez(RESULTS / f"e2rows_{name}.npz", blocks=np.array(BLOCKS), **arrays)
        log.info("%s: %d rows, Xpv %s, Xours %s, answers present S1 %d / S2 %d molecules (%.0fs)", name, len(arrays["Y"]),
                 arrays["Xpv"].shape, arrays["Xours"].shape,
                 len({m for m, y, s in zip(arrays["mol"], arrays["Y"], arrays["S"]) if y and s == 0}),
                 len({m for m, y, s in zip(arrays["mol"], arrays["Y"], arrays["S"]) if y and s == 1}), time.time() - start)


if __name__ == "__main__":
    main()
