"""ICEBERG similarity inside Engine 2 isomer clusters (track B check), for one or more weight sets.

Inputs: results/isoclusters_<split>.parquet (scripts/export_isomer_jobs.py) and the scorer outputs
results/iceberg<tag>__iso_<split>.parquet (scripts/iceberg_score.py --tag). Molecules without an ICEBERG
score (no [M+H]+/[M+Na]+ spectrum) keep their order. Within each cluster the stage-1 order is replaced by
z(s1) + w * z(ICEBERG cosine), slots kept, and the answer's full-list reciprocal rank (top 25) is compared
with the stage-1 order. Reported per scenario, on all scored molecules and on those whose answer is not in
MassSpecGym (the pretraining set), with a paired bootstrap CI.
"""

import argparse
import logging

import numpy as np
import pandas as pd

from casmi.data import ROOT

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"


def z(x: pd.Series) -> pd.Series:
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-12 else x * 0.0


def rr_after(cl: pd.DataFrame, col: str) -> pd.Series:
    """Answer's reciprocal rank when the cluster's slots are refilled in `col` order."""
    out = {}
    for key, g in cl.groupby(["scenario", "molecule_id"]):
        slots = np.sort(g["rank1"].to_numpy())
        order = g.sort_values(col, ascending=False)
        ans = np.flatnonzero(order["y"].to_numpy())
        out[key] = 1.0 / slots[ans[0]] if len(ans) and slots[ans[0]] <= 25 else 0.0
    return pd.Series(out)


def ci(d: np.ndarray, n: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="np_examples")
    ap.add_argument("--tags", nargs="+", default=[""], help="scorer tags, '' = MassSpecGym weights")
    ap.add_argument("--feature", default="ice_cos_sqrt")
    ap.add_argument("--model", default="iceberg", choices=("iceberg", "glacier"))
    ap.add_argument("--keep", default="", help="parquet with molecule_id (+ fold): evaluate only these molecules")
    ap.add_argument("--fold", type=int, default=None, help="with --keep: only molecules of this fold")
    ap.add_argument("--weights", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0, 1e6])
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    base = pd.read_parquet(RESULTS / f"isoclusters_{a.split}.parquet")
    if a.keep:
        keep = pd.read_parquet(RESULTS / a.keep)
        if a.fold is not None:
            keep = keep[keep["fold"] == a.fold]
        base = base[base["molecule_id"].isin(keep["molecule_id"])]
    for tag in a.tags:
        ice = pd.read_parquet(RESULTS / f"{a.model}{tag}__iso_{a.split}.parquet")[["molecule_id", "sid", a.feature]]
        cl = base.merge(ice, on=["molecule_id", "sid"], how="left")
        scored = cl.groupby(["scenario", "molecule_id"])[a.feature].transform(lambda s: s.notna().mean() > 0.5)
        cl = cl[scored].copy()
        cl[a.feature] = cl.groupby(["scenario", "molecule_id"])[a.feature].transform(lambda s: s.fillna(s.min()))
        g = cl.groupby(["scenario", "molecule_id"])
        cl["zs"] = g["s1"].transform(z)
        cl["zi"] = g[a.feature].transform(z)
        r0 = rr_after(cl, "s1")
        in_msg = cl.groupby(["scenario", "molecule_id"])["in_msg"].first()
        for w in a.weights:
            cl["mix"] = cl["zs"] + w * cl["zi"]
            d = rr_after(cl, "mix") - r0
            for scen in ("S1", "S2"):
                for sub, keep in (("all", in_msg.loc[scen] | True), ("not in MSG", ~in_msg.loc[scen])):
                    dd = d.loc[scen][keep].to_numpy()
                    lo, hi = ci(dd)
                    log.info("tag %-8s w %-6g %s %-10s n %3d: MRR %.4f -> %+.4f (CI %+.4f..%+.4f)", tag or "msg", w,
                             scen, sub, len(dd), r0.loc[scen][keep].mean(), dd.mean(), lo, hi)


if __name__ == "__main__":
    main()
