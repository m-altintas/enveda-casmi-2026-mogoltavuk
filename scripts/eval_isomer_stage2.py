"""Second-stage isomer reranker over Engine 2 rows (gap-closing track A).

Error decomposition (scripts/diagnose_errors.py): when Engine 2 misses rank 1 on NP-like splits, the winner is an
isomer of the answer 92-96% of the time. Isomer features fed into the global ranker were diluted before, so this
trains a separate LambdaRank model only on the isomer cluster at the top of each list: the candidates among the
stage-1 top `--top` with the stage-1 leader's neutral mass (2 mDa). Slots are kept; only the order inside the
cluster changes.

Cross-fitting: stage 1 (the core's second ranker) is fitted on half A (holdout + sim) to score half B (np + lib6)
and the other way round, so every row has an out-of-fold stage-1 score. Stage 2 trains on A's clusters and is
judged on B (np_examples and lib6 separately), with a paired bootstrap CI on the MRR@25 change.
"""

import argparse
import logging
import pickle
import sys
import types

import numpy as np
import pandas as pd

from casmi.data import ROOT

sys.modules.setdefault("pv_fp", types.SimpleNamespace(molecule_logits=lambda *a, **k: None))
from casmi.engine2 import engine as E  # noqa: E402
from casmi.engine2.rows import PoolByKey  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
POOL_DIR = ROOT / "data" / "external" / "abo-v2-pool"
BASE_WIDTH = 31
ISOMER_TOL = 0.002
HALF_A = ["holdout_2000_s0", "sim3000_s1_k0", "sim3000_s1_k1", "sim3000_s1_k2"]
HALF_B = ["np_examples", "lib_gnps", "lib_riken", "lib_mona", "lib_msdial", "lib_massbank", "lib_pluskal_ms2"]


def load(splits: list[str], P: PoolByKey) -> pd.DataFrame:
    parts = []
    for name in splits:
        z = np.load(RESULTS / f"e2rows_{name}.npz", allow_pickle=True)
        X = np.delete(z["Xours"], range(BASE_WIDTH, BASE_WIDTH + 3), axis=1).astype(np.float32)
        parts.append(pd.DataFrame({"split": name, "S": z["S"], "mol": z["mol"].astype(str), "y": z["Y"].astype(bool),
                                   "mass": P.mass[P.idx(z["key"])], "X": list(X)}))
    df = pd.concat(parts, ignore_index=True)
    df["group"] = df["split"] + "|" + df["mol"] + "|" + df["S"].astype(str)
    libmax = {}
    for name in splits:
        for s, scen in enumerate(("S1", "S2")):
            for r in pickle.load(open(RESULTS / f"e2ch_{name}_{scen}.pkl", "rb")):
                libmax[f"{name}|{r['mid']}|{s}"] = float(np.max(r["lib"])) if len(r["lib"]) else 0.0
    df["libmax"] = df["group"].map(libmax).fillna(0.0)
    return df


def stage1(train: pd.DataFrame, test: pd.DataFrame, seeds: int) -> np.ndarray:
    X, Y, S = np.stack(train["X"]), train["y"].to_numpy(), train["S"].to_numpy()
    models = [E._hgb(X, Y, np.where(S == 0, w, 1.0 - w), sd, E.RANK.GBM)
              for w in E.RANK.W_A for sd in E.RANK.SEEDS[:seeds]]
    Xt = np.stack(test["X"])
    return np.mean([m.predict_proba(Xt)[:, 1] for m in models], axis=0)


def clusters(df: pd.DataFrame, top: int) -> pd.DataFrame:
    """Stage-1 rank, cluster membership and stage-2 features for every row."""
    df = df.copy()
    df["rank1"] = df.groupby("group")["s1"].rank(ascending=False, method="first").astype(int)
    lead = df[df["rank1"] == 1].set_index("group")
    df["lead_mass"] = df["group"].map(lead["mass"])
    df["lead_s1"] = df["group"].map(lead["s1"])
    df["in_cl"] = (df["rank1"] <= top) & ((df["mass"] - df["lead_mass"]).abs() <= ISOMER_TOL)
    df["gap"] = df["lead_s1"] - df["s1"]
    return df


def features(df: pd.DataFrame) -> np.ndarray:
    return np.hstack([np.stack(df["X"]), df[["s1", "rank1", "gap"]].to_numpy(np.float32)])


def rr(df: pd.DataFrame, col: str) -> pd.Series:
    rank = df.groupby("group")[col].rank(ascending=False, method="first")
    hit = rank[df["y"]]
    out = pd.Series(0.0, index=df["group"].unique())
    out[df.loc[hit.index, "group"].to_numpy()] = np.where(hit <= 25, 1.0 / hit, 0.0)
    return out


def paired_ci(d: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--taus", type=float, nargs="+", default=[1.01, 0.9, 0.8, 0.7, 0.6, 0.5])
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    import lightgbm as lgb

    P = PoolByKey(POOL_DIR)
    A, B = load(HALF_A, P), load(HALF_B, P)
    A["s1"], B["s1"] = stage1(B, A, a.seeds), stage1(A, B, a.seeds)
    A, B = clusters(A, a.top), clusters(B, a.top)
    tr = A[A["in_cl"] & A["group"].isin(A.loc[A["in_cl"] & A["y"], "group"])].sort_values("group", kind="stable")
    log.info("stage 2 train: %d rows, %d clusters", len(tr), tr["group"].nunique())
    rk = lgb.LGBMRanker(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    rk.fit(features(tr), tr["y"].astype(int), group=tr.groupby("group", sort=False).size().to_numpy())
    # Reorder inside each cluster: cluster rows take the cluster's stage-1 scores in stage-2 order (slots kept).
    B["s2"] = B["s1"]
    cl = B[B["in_cl"]].copy()
    cl["z"] = rk.predict(features(cl))
    for g, sub in cl.groupby("group"):
        B.loc[sub.sort_values("z", ascending=False).index, "s2"] = np.sort(sub["s1"].to_numpy())[::-1]
    # Gate: stage 2 only where no library spectrum matches well (class-2-like molecules); tau chosen on lib6.
    for tau in a.taus:
        B["sg"] = np.where(B["libmax"] < tau, B["s2"], B["s1"])
        for name, part in [("lib6", B[B["split"] != "np_examples"]), ("np_examples", B[B["split"] == "np_examples"])]:
            d = {}
            for s in (0, 1):
                sub = part[part["S"] == s]
                r1, r2 = rr(sub, "s1"), rr(sub, "sg")
                d[s] = (r2 - r1).to_numpy()
                lo, hi = paired_ci(d[s])
                log.info("tau %.2f %s S%d: MRR %.4f -> %.4f (%+.4f, 95%% CI %+.4f..%+.4f)", tau, name, s + 1,
                         r1.mean(), r2.mean(), d[s].mean(), lo, hi)
            log.info("tau %.2f %s mix 0.2 S1 + 0.8 S2: %+.4f", tau, name, 0.2 * d[0].mean() + 0.8 * d[1].mean())


if __name__ == "__main__":
    main()
