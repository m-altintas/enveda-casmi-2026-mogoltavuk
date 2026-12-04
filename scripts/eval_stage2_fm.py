"""Learned isomer-cluster ranker with forward-model features (D3), against the fixed ICE/GL mix.

Inputs: results/s2clusters.parquet (scripts/export_stage2_clusters.py) and the scorer outputs
results/{iceberg,glacier}<tag>__s2_<split>.parquet (scripts/iceberg_score.py). Inside each cluster the slots are
kept and only the order changes. Compared orders:
- s1: cross-fitted stage 1 (Engine 2 alone);
- mix: z(s1) + w * (z(ICE) + z(GL)), the frozen core's fixed fusion;
- s2: LambdaRank on stage-1 features + forward-model features, trained on one half, judged on the other;
- s2 lock1: the same with the stage-1 leader kept at rank 1.
Training half A (holdout + sim) is judged on B's np_examples and lib6, and B's lib6 is used to judge A as a
second check. Paired bootstrap CI on the MRR@25 change, per scenario.
"""

import argparse
import logging

import numpy as np
import pandas as pd

from casmi.data import ROOT

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
BASE_WIDTH = 31
FM = {"ice": "iceberg", "gl": "glacier"}


def zs(s: pd.Series) -> pd.Series:
    sd = s.std()
    return (s - s.mean()) / sd if sd > 1e-12 else s * 0.0


def load(tag: str, feature: str) -> pd.DataFrame:
    cl = pd.read_parquet(RESULTS / "s2clusters.parquet")
    size = cl.groupby("group")["sid"].transform("size")
    cl = cl[size > 1].reset_index(drop=True)
    cl["size"] = cl.groupby("group")["sid"].transform("size")
    xs = []
    for name, part in cl.groupby("split", sort=False):
        X = np.load(RESULTS / f"e2rows_{name}.npz", allow_pickle=True)["Xours"]
        X = np.delete(X, range(BASE_WIDTH, BASE_WIDTH + 3), axis=1).astype(np.float32)
        xs.append(pd.Series(list(X[part["row"].to_numpy()]), index=part.index))
    cl["X"] = pd.concat(xs)
    for short, model in FM.items():
        parts = []
        for name in cl["split"].unique():
            path = RESULTS / f"{model}{tag}__s2_{name}.parquet"
            if path.exists():
                parts.append(pd.read_parquet(path)[["molecule_id", "sid", feature]].assign(split=name))
        sc = pd.concat(parts).rename(columns={"molecule_id": "mol", feature: short})
        cl = cl.merge(sc, on=["split", "mol", "sid"], how="left")
    g = cl.groupby("group")
    for short in FM:
        cl[f"{short}_has"] = g[short].transform(lambda s: s.notna().mean())
        filled = g[short].transform(lambda s: s.fillna(s.min()) if s.notna().any() else s.fillna(0.0))
        cl[f"{short}_f"] = filled
        cl[f"{short}_z"] = filled.groupby(cl["group"]).transform(zs)
        cl[f"{short}_rk"] = filled.groupby(cl["group"]).rank(ascending=False, method="min")
        cl[f"{short}_gapmax"] = filled.groupby(cl["group"]).transform("max") - filled
        lead = cl[cl["rank1"] == cl.groupby("group")["rank1"].transform("min")].set_index("group")[f"{short}_z"]
        cl[f"{short}_vs_lead"] = cl[f"{short}_z"] - cl["group"].map(lead)
    cl["s1_z"] = g["s1"].transform(zs)
    cl["crank"] = g["rank1"].rank(method="first")
    return cl


def features(df: pd.DataFrame) -> np.ndarray:
    extra = ["s1", "rank1", "gap", "libmax", "size", "s1_z", "crank"]
    for short in FM:
        extra += [f"{short}_f", f"{short}_has", f"{short}_z", f"{short}_rk", f"{short}_gapmax", f"{short}_vs_lead"]
    return np.hstack([np.stack(df["X"]), df[extra].to_numpy(np.float32)])


def rr(df: pd.DataFrame, col: str) -> pd.Series:
    """Answer's reciprocal rank when the cluster's slots are refilled in `col` order (groups with the answer)."""
    out = {}
    for grp, sub in df.groupby("group"):
        slots = np.sort(sub["rank1"].to_numpy())
        ans = np.flatnonzero(sub.sort_values(col, ascending=False)["y"].to_numpy())
        out[grp] = 1.0 / slots[ans[0]] if len(ans) and slots[ans[0]] <= 25 else 0.0
    return pd.Series(out)


def ci(d: np.ndarray, n: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def fit(tr: pd.DataFrame):
    import lightgbm as lgb

    tr = tr[tr["group"].isin(tr.loc[tr["y"], "group"])].sort_values(["group", "rank1"], kind="stable")
    rk = lgb.LGBMRanker(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    rk.fit(features(tr), tr["y"].astype(int), group=tr.groupby("group", sort=False).size().to_numpy())
    log.info("fitted on %d rows, %d clusters", len(tr), tr["group"].nunique())
    return rk


def report(te: pd.DataFrame, label: str, weights: list[float]) -> None:
    te = te[te["group"].isin(te.loc[te["y"], "group"])].copy()
    lead = te.groupby("group")["s1"].transform("max") == te["s1"]
    te["s2_lock1"] = np.where(lead, np.inf, te["s2"])
    cols = {"s2": "s2", "s2 lock1": "s2_lock1"}
    for w in weights:
        te[f"mix{w}"] = te["s1_z"] + w * (te["ice_z"] + te["gl_z"])
        cols[f"mix w{w}"] = f"mix{w}"
    for s in (0, 1):
        sub = te[te["S"] == s]
        r0 = rr(sub, "s1")
        for name, col in cols.items():
            d = (rr(sub, col) - r0).to_numpy()
            lo, hi = ci(d)
            log.info("%-12s S%d %-10s n %4d: MRR %.4f %+.4f (CI %+.4f..%+.4f)", label, s + 1, name, len(d), r0.mean(),
                     d.mean(), lo, hi)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="")
    ap.add_argument("--feature", default="ice_cos_sqrt")
    ap.add_argument("--weights", type=float, nargs="+", default=[0.5, 1.0])
    ap.add_argument("--b-only", action="store_true", help="half B only: lib6 -> np_examples (A not scored yet)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cl = load(a.tag, a.feature)
    if a.b_only:
        npx = cl[cl["split"] == "np_examples"].copy()
        npx["s2"] = fit(cl[cl["split"].str.startswith("lib_")]).predict(features(npx))
        report(npx, "lib6->np", a.weights)
        return
    half_a = cl["split"].str.startswith(("holdout", "sim"))
    is_np = cl["split"] == "np_examples"
    A, B = cl[half_a].copy(), cl[~half_a].copy()
    B["s2"] = fit(A).predict(features(B))
    report(B[B["split"] == "np_examples"], "A->np", a.weights)
    report(B[B["split"] != "np_examples"], "A->lib6", a.weights)
    lib6 = cl[~half_a & ~is_np]
    A["s2"] = fit(lib6).predict(features(A))
    report(A, "lib6->A", a.weights)
    rest = cl[~is_np].copy()
    npx = cl[is_np].copy()
    npx["s2"] = fit(rest).predict(features(npx))
    report(npx, "A+lib6->np", a.weights)


if __name__ == "__main__":
    main()
