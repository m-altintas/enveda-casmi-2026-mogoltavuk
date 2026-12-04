"""Isomer clusters for the learned stage-2 ranker (D3), with forward-model scoring jobs.

Stage 1 (the core's second ranker) is cross-fitted exactly as in eval_isomer_stage2.py: fitted on half A
(holdout + sim) to score half B (np + lib6) and the other way round. The cluster is the stage-1 top `--top` rows
sharing the leader's neutral mass (2 mDa). Writes
- results/s2clusters.parquet: split, S, mol, group, row (index into e2rows_<split>.npz), sid, s1, rank1, gap, y,
  libmax, for every cluster row of every split;
- results/iceberg_jobs_s2_<split>.parquet and results/iceberg_queries_<split>.parquet for scripts/iceberg_score.py.

    python scripts/export_stage2_clusters.py
"""

import argparse
import logging
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.data import ROOT

sys.path.insert(0, str(Path(__file__).parent))
sys.modules.setdefault("pv_fp", types.SimpleNamespace(molecule_logits=lambda *a, **k: None))
from eval_isomer_stage2 import HALF_A, HALF_B, POOL_DIR, clusters, load, stage1  # noqa: E402
from iceberg_export import query_table  # noqa: E402

from casmi.engine2.rows import PoolByKey  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
COLS = ["split", "S", "mol", "group", "row", "sid", "s1", "rank1", "gap", "y", "libmax"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    P = PoolByKey(POOL_DIR)
    A, B = load(HALF_A, P), load(HALF_B, P)
    for df in (A, B):
        df["row"] = df.groupby("split").cumcount()
        df["sid"] = np.concatenate([np.load(RESULTS / f"e2rows_{n}.npz", allow_pickle=True)["key"].astype(str)
                                    for n in df["split"].unique()])
    A["s1"], B["s1"] = stage1(B, A, a.seeds), stage1(A, B, a.seeds)
    cl = pd.concat([clusters(A, a.top), clusters(B, a.top)], ignore_index=True)
    cl = cl[cl["in_cl"]][COLS].reset_index(drop=True)
    cl.to_parquet(RESULTS / "s2clusters.parquet", index=False)
    size = cl.groupby("group").size()
    log.info("%d cluster rows, %d groups, multi-member %d, answer in cluster %d", len(cl), len(size),
             int((size > 1).sum()), int(cl["y"].sum()))
    multi = cl[cl["group"].map(size) > 1]
    for name, part in multi.groupby("split"):
        jobs = part.groupby(["mol", "sid"], as_index=False)["rank1"].min()
        jobs = jobs.rename(columns={"mol": "molecule_id", "rank1": "rank"})
        jobs["smiles"] = P.smiles[P.idx(jobs["sid"])]
        jobs.to_parquet(RESULTS / f"iceberg_jobs_s2_{name}.parquet", index=False)
        qpath = RESULTS / f"iceberg_queries_{name}.parquet"
        if not qpath.exists():
            query_table(name, set(jobs["molecule_id"])).to_parquet(qpath, index=False)
        log.info("%s: %d jobs, %d molecules", name, len(jobs), jobs["molecule_id"].nunique())


if __name__ == "__main__":
    main()
