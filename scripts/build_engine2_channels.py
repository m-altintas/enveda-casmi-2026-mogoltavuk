"""Engine 2 channels (plan E3) for the CV splits, with the engine's own code (casmi.engine2.engine).

Per split and scenario: the library is train.parquet with raw peaks (engine.load_library); a library row
is visible only if `Split.reference_rows(scenario)` allows it (others get row_p = -1, so neither the
library channel nor the analog representatives can see them). Pool = abo-v2-pool (train ∪ COCONUT,
metric keys, FPNet bit space). Under S2 the withheld structures that the pool holds only as train
structures (src 1) are removed: at test time a class-2 answer is in the pool only via COCONUT (plan E2).
The FPNet channel (E4) and fragments (E5) are added later; here zlog is None.

Writes results/e2ch_<split>_<scenario>.pkl: list of per-molecule dicts (engine.compute_channels records)
with pool indices replaced by metric keys (`cand_key`, `ana`, `anapol` as (key, sim)).
"""

import argparse
import logging
import pickle
import sys
import time
import types

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi.data import RAW_DIR, ROOT, load_train_meta
from casmi.splits import KEY, Split

sys.modules.setdefault("pv_fp", types.SimpleNamespace(molecule_logits=lambda *a, **k: None))  # FPNet comes in E4
from casmi.engine2 import engine as E  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
SPLITS = ROOT / "data" / "splits"
POOL_DIR = ROOT / "data" / "external" / "abo-v2-pool"
TRAIN = RAW_DIR / "train.parquet"
QUERY_COLS = ["precursor_mz", "adduct", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities",
              "collision_energy_ev", "instrument_type"]
N_ANALOG = 200  # the core's runtime setting (eng_runner: E.CFG.N_ANALOG = 200)


def load_pool() -> dict:
    meta = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key", "smiles", "mass", "src"])
    return dict(fp=np.load(POOL_DIR / "pool_fp.npy", mmap_mode="r"), mass=meta["mass"].to_numpy(),
                keys=meta["key"].to_numpy(dtype=object), smiles=meta["smiles"].to_numpy(dtype=object),
                src=meta["src"].to_numpy())


def scenario_pool(full: dict, split: Split, scenario: str) -> dict:
    """The pool the scenario may rank (S2: withheld train-only structures removed), as engine.POOL."""
    keep = np.ones(len(full["keys"]), dtype=bool)
    if scenario == "S2":
        keep &= ~(np.isin(full["keys"], list(split.query_keys)) & (full["src"] == 1))
    P = {k: (np.asarray(v[keep]) if k != "fp" else v[np.flatnonzero(keep)]) for k, v in full.items()}
    P["k2i"] = pd.Series(np.arange(int(keep.sum())), index=P["keys"])
    return P


def queries(split: Split, keys: np.ndarray) -> pd.DataFrame:
    """The split's query rows of train.parquet, read row group by row group (the full peak columns are ~5 GB)."""
    rows = np.sort(split.query_rows)
    f = pq.ParquetFile(TRAIN)
    parts, start = [], 0
    for g in range(f.num_row_groups):
        n = f.metadata.row_group(g).num_rows
        local = rows[(rows >= start) & (rows < start + n)] - start
        if len(local):
            parts.append(f.read_row_group(g, columns=QUERY_COLS).take(local).to_pandas())
        start += n
    te = pd.concat(parts, ignore_index=True)
    te.insert(0, "molecule_id", keys[rows])
    return te


def keyed(rec: dict, P: dict) -> dict:
    out = {k: v for k, v in rec.items() if k not in ("cand", "ana", "anapol")}
    out["cand_key"] = P["keys"][rec["cand"]]
    for name in ("ana", "anapol"):
        out[name] = [(P["keys"][p], s) for p, s in rec.get(name, [])]
    return out


def check_leakage(recs: list, split: Split, scenario: str) -> None:
    """S2: no query structure among analogs or with library evidence. Both: query rows were invisible."""
    if scenario != "S2":
        return
    qk = split.query_keys
    for r in recs:
        if any(k in qk for k, _ in r["ana"] + r["anapol"]):
            raise AssertionError(f"S2 leak: query structure among the analogs of {r['mid']}")
        if len(r["cand_key"]) and np.any(np.isin(r["cand_key"], list(qk)) & (r["lib"] > 0)):
            raise AssertionError(f"S2 leak: library evidence for a query structure in {r['mid']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", nargs="+", default=["np_examples", "holdout_2000_s0", "sim3000_s1_k0",
                                                    "sim3000_s1_k1", "sim3000_s1_k2"])
    ap.add_argument("--scenarios", nargs="+", default=["S1", "S2"])
    ap.add_argument("--limit", type=int, default=0, help="first N molecules only (timing runs)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    E.CFG.N_ANALOG = N_ANALOG
    meta = load_train_meta()
    keys = meta[KEY].to_numpy(dtype=object)
    L = E.load_library(str(TRAIN))
    del L["ik"], L["smi"]
    full = load_pool()
    for name in args.splits:
        split = Split.load(SPLITS / f"{name}.npz")
        te = queries(split, keys)
        if args.limit:
            te = te[te["molecule_id"].isin(sorted(te["molecule_id"].unique())[: args.limit])]
        for scen in args.scenarios:
            start = time.time()
            P = scenario_pool(full, split, scen)
            E.POOL = P
            row_p = P["k2i"].reindex(keys).fillna(-1).to_numpy(dtype=np.int64)
            visible = np.zeros(len(keys), dtype=bool)
            visible[split.reference_rows(meta, scen)] = True
            row_p[~visible] = -1
            assert (row_p[split.query_rows] == -1).all()
            L["row_p"] = row_p
            I = E.build_index(L)
            mols, recs = E.compute_channels(L, I, ([], [], "cpu"), te)
            recs = [keyed(r, P) for r in recs]
            check_leakage(recs, split, scen)
            with open(RESULTS / f"e2ch_{name}_{scen}{args.tag}.pkl", "wb") as f:
                pickle.dump(recs, f, protocol=pickle.HIGHEST_PROTOCOL)
            n_spec = len(te)
            log.info("%s/%s: %d molecules, %d spectra, pool %d, %.0fs (%.2f s/spectrum)", name, scen, len(recs), n_spec,
                     len(P["keys"]), time.time() - start, (time.time() - start) / max(n_spec, 1))
            del I


if __name__ == "__main__":
    main()
