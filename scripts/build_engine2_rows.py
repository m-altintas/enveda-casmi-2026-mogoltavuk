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

import numpy as np

from casmi.data import ROOT

sys.modules.setdefault("pv_fp", types.SimpleNamespace(molecule_logits=lambda *a, **k: None))
from casmi.engine2.rows import BLOCKS, PoolByKey, frag_channels, fragment_masses, molecule_rows  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
POOL_DIR = ROOT / "data" / "external" / "abo-v2-pool"
FRAG_CACHE = RESULTS / "e2frag.pkl"


def fragments(keys: set, P: PoolByKey, workers: int) -> dict:
    cache = pickle.load(open(FRAG_CACHE, "rb")) if FRAG_CACHE.exists() else {}
    todo = sorted(k for k in keys if k not in cache)
    if todo:
        start = time.time()
        cache.update(fragment_masses(todo, P, workers))
        pickle.dump(cache, open(FRAG_CACHE, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
        log.info("fragments: %d new structures (%.0fs), cache %d", len(todo), time.time() - start, len(cache))
    return cache


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", nargs="+", default=["np_examples", "holdout_2000_s0", "sim3000_s1_k0",
                                                    "sim3000_s1_k1", "sim3000_s1_k2"])
    ap.add_argument("--fpnet", default="fpnetabo2", help="results/fpnetz_<fpnet>_<split>.npz")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    P = PoolByKey(POOL_DIR)
    for name in args.splits:
        start = time.time()
        recs = {s: [r for r in pickle.load(open(RESULTS / f"e2ch_{name}_{s}.pkl", "rb")) if len(r["cand_key"])]
                for s in ("S1", "S2")}
        zpath = RESULTS / f"fpnetz_{args.fpnet}_{name}.npz"
        if zpath.exists():
            zf = np.load(zpath)
            zmap = dict(zip(zf["keys"], zf["z"]))
        else:  # Xours never uses FPNet; Xpv gets zlog None
            log.warning("%s missing: Xpv without FPNet logits", zpath.name)
            zmap = {}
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
