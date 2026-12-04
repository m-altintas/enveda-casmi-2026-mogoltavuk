"""ICEBERG jobs for the Engine 2 isomer clusters (track B evaluation; run in casmi-2026).

For each split and scenario, the core's second ranker (fitted on `--train` rows, structurally disjoint from
the split) scores the molecule's candidates; the cluster is the stage-1 top `--top` rows that share the
leader's neutral mass (2 mDa), the rows a forward model can reorder. Writes
- results/iceberg_jobs_iso_<split>.parquet: molecule_id, sid (metric key), rank, smiles, for scripts/iceberg_score.py;
- results/isoclusters_<split>.parquet: scenario, molecule_id, sid, s1, rank1, y (answer), in_msg (answer in
  MassSpecGym, ICEBERG's pretraining set);
- results/iceberg_queries_<split>.parquet (scripts/iceberg_export.py's query_table).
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
from eval_isomer_stage2 import BASE_WIDTH, ISOMER_TOL  # noqa: E402
from iceberg_export import MSG_KEYS, query_table  # noqa: E402

from casmi.engine2 import engine as E  # noqa: E402
from casmi.engine2.rows import PoolByKey  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
POOL_DIR = ROOT / "data" / "external" / "abo-v2-pool"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", nargs="+", default=["np_examples"])
    ap.add_argument("--train", type=Path, default=Path("build/e2eval_old_nonp/sim_rank_rows_nofp.npz"))
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    t = np.load(a.train)
    models = [E._hgb(t["X"], t["Y"], np.where(t["S"] == 0, w, 1.0 - w), sd, E.RANK.GBM)
              for w in E.RANK.W_A for sd in E.RANK.SEEDS[: a.seeds]]
    P = PoolByKey(POOL_DIR)
    msg = set(pd.read_parquet(MSG_KEYS)["inchikey14"])
    for name in a.splits:
        z = np.load(RESULTS / f"e2rows_{name}.npz", allow_pickle=True)
        X = np.delete(z["Xours"], range(BASE_WIDTH, BASE_WIDTH + 3), axis=1).astype(np.float32)
        df = pd.DataFrame({"scenario": np.where(z["S"] == 0, "S1", "S2"), "molecule_id": z["mol"].astype(str),
                           "sid": z["key"].astype(str), "y": z["Y"].astype(bool),
                           "s1": np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)})
        df["mass"] = P.mass[P.idx(df["sid"])]
        g = df.groupby(["scenario", "molecule_id"])
        df["rank1"] = g["s1"].rank(ascending=False, method="first").astype(int)
        lead = df[df["rank1"] == 1].set_index(["scenario", "molecule_id"])["mass"]
        df["lead_mass"] = [lead[k] for k in zip(df["scenario"], df["molecule_id"])]
        cl = df[(df["rank1"] <= a.top) & ((df["mass"] - df["lead_mass"]).abs() <= ISOMER_TOL)].copy()
        cl["in_msg"] = cl["molecule_id"].isin(msg)
        cl[["scenario", "molecule_id", "sid", "s1", "rank1", "y", "in_msg"]].to_parquet(
            RESULTS / f"isoclusters_{name}.parquet", index=False)
        jobs = cl.groupby(["molecule_id", "sid"], as_index=False)["rank1"].min().rename(columns={"rank1": "rank"})
        jobs["smiles"] = P.smiles[P.idx(jobs["sid"])]
        jobs.to_parquet(RESULTS / f"iceberg_jobs_iso_{name}.parquet", index=False)
        q = query_table(name, None)
        q.to_parquet(RESULTS / f"iceberg_queries_{name}.parquet", index=False)
        multi = cl.groupby(["scenario", "molecule_id"]).size()
        log.info("%s: %d jobs, %d structures; clusters per scenario %s, median size %d, answer in cluster %d; "
                 "%d query spectra, adducts %s", name, len(jobs), jobs["sid"].nunique(),
                 multi.groupby(level=0).size().to_dict(), int(multi.median()), int(cl["y"].sum()), len(q),
                 q["adduct"].value_counts().head(4).to_dict())


if __name__ == "__main__":
    main()
