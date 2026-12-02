"""Where Engine 2 loses MRR on NP-like splits: error decomposition per scenario (gap-closing triage).

For each molecule of each split/scenario, with the core's second ranker fitted on `--train` rows
(scripts/build_e2rows_dataset.py output, structurally disjoint from the evaluated splits):
- absent: the answer is not in the scenario's pool (S2 drops train-only structures; a class-3 proxy);
- missed: in the pool but not among the molecule's candidates (mass/formula window);
- ranked: answer rank among the candidates, bucketed 1 / 2-5 / 6-25 / >25.
For molecules with the answer ranked 2+, whether the rank-1 candidate has the answer's neutral mass
(within 2 mDa: an isomer confusion) or not (a formula/adduct error).
Prints a table and writes results/diagnose_<tag>.csv (one row per molecule and scenario).
"""

import argparse
import logging
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.data import ROOT

sys.modules.setdefault("pv_fp", types.SimpleNamespace(molecule_logits=lambda *a, **k: None))
from casmi.engine2 import engine as E  # noqa: E402
from casmi.engine2.rows import PoolByKey  # noqa: E402
from casmi.splits import Split  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
SPLITS = ROOT / "data" / "splits"
POOL_DIR = ROOT / "data" / "external" / "abo-v2-pool"
BASE_WIDTH = 31
ISOMER_TOL = 0.002


def fit(path: Path, seeds: int) -> list:
    t = np.load(path)
    return [E._hgb(t["X"], t["Y"], np.where(t["S"] == 0, w, 1.0 - w), sd, E.RANK.GBM)
            for w in E.RANK.W_A for sd in E.RANK.SEEDS[:seeds]]


def bucket(rank: int) -> str:
    return "1" if rank == 1 else "2-5" if rank <= 5 else "6-25" if rank <= 25 else ">25"


def diagnose(name: str, models: list, P: PoolByKey) -> pd.DataFrame:
    z = np.load(RESULTS / f"e2rows_{name}.npz", allow_pickle=True)
    X = np.delete(z["Xours"], range(BASE_WIDTH, BASE_WIDTH + 3), axis=1).astype(np.float32)
    p = np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)
    split = Split.load(SPLITS / f"{name}.npz")
    rows = []
    for s, scen in enumerate(("S1", "S2")):
        recs = pickle.load(open(RESULTS / f"e2ch_{name}_{scen}.pkl", "rb"))
        m_s = z["S"] == s
        by_mol = {mid: np.flatnonzero(m_s & (z["mol"] == mid)) for mid in np.unique(z["mol"][m_s])}
        for r in recs:
            mid = r["mid"]
            in_pool = mid in P.k2i.index and not (scen == "S2" and P.src[P.k2i[mid]] == 1)
            row = {"split": name, "scenario": scen, "mol": mid, "n_cand": len(r["cand_key"]), "rr": 0.0}
            idx = by_mol.get(mid, np.array([], int))
            keys, sc = z["key"][idx], p[idx]
            if not in_pool:
                row["status"] = "absent"
            elif mid not in set(keys):
                row["status"] = "missed"
            else:
                rank = 1 + int((sc > sc[keys == mid].max()).sum())
                row.update(status=bucket(rank), rr=1.0 / rank if rank <= 25 else 0.0)
                if rank > 1:
                    top = keys[np.argmax(sc)]
                    row["top1_isomer"] = abs(P.mass[P.k2i[top]] - P.mass[P.k2i[mid]]) <= ISOMER_TOL
                row["n_isomers"] = int(np.sum(np.abs(P.mass[P.idx(keys)] - P.mass[P.k2i[mid]]) <= ISOMER_TOL))
            rows.append(row)
    assert len(split.truth) >= len({r["mol"] for r in rows})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, default=Path("build/e2eval_old_nonp/sim_rank_rows_nofp.npz"))
    ap.add_argument("--splits", nargs="+", default=["np_examples", "lib_gnps", "lib_riken", "lib_mona", "lib_msdial",
                                                    "lib_massbank", "lib_pluskal_ms2"])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--tag", default="e2")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    models = fit(a.train, a.seeds)
    P = PoolByKey(POOL_DIR)
    df = pd.concat([diagnose(n, models, P) for n in a.splits], ignore_index=True)
    df.to_csv(RESULTS / f"diagnose_{a.tag}.csv", index=False)
    order = ["absent", "missed", ">25", "6-25", "2-5", "1"]
    for grp, sub in [("np_examples", df[df.split == "np_examples"]), ("lib6", df[df.split != "np_examples"])]:
        tab = pd.crosstab(sub["scenario"], sub["status"], normalize="index").reindex(columns=order, fill_value=0)
        print(f"\n== {grp}: status share per scenario (MRR {sub.groupby('scenario').rr.mean().round(4).to_dict()})")
        print(tab.round(3).to_string())
        wrong = sub[sub["status"].isin(["2-5", "6-25", ">25"])]
        print("rank-1 is an isomer of the answer:", wrong.groupby("scenario").top1_isomer.mean().round(3).to_dict(),
              "| median isomers among candidates:", wrong.groupby("scenario").n_isomers.median().to_dict())


if __name__ == "__main__":
    main()
