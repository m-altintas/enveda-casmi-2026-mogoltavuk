"""List-layout tests on the calibrated CV: pool-first slots and RRF fusion with the doc-free ranker.

Starts from the deployed system (OOF ranker scores + fragment rerank) dumped with
`cv_docweight.py --dump --dump-pool` (every pool candidate kept: train-library or COCONUT
structure). Layouts, after the public frozen core (docs/research/2026-11-22-frozen-core-gap.md):

- pool_first: pool candidates in score order, PubChem-only candidates in score order placed at
  fixed 1-based slots (e.g. 2,4,6,8,10); the rest of the PubChem-only list follows the pool.
- rrf: 1/(k + r_main) + w/(k + r_nodoc) over the union of both lists (missing list = no term).

Scored with casmi.calibration (weights from results/calibration_weights.parquet), paired bootstrap
against the deployed order.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_candidate_fps import structure_ids  # noqa: E402
from calibrate_cv import paired_ci  # noqa: E402
from cv_docweight import HOLD, rr  # noqa: E402

from casmi.calibration import predict  # noqa: E402
from casmi.data import ROOT  # noqa: E402
from casmi.fragments import rerank  # noqa: E402
from casmi.splits import Split  # noqa: E402

RESULTS = ROOT / "results"
S1_SHARE, ZERO = 0.2, 0.16


def deployed(tag: str, frag_file: str, scen: str) -> pd.DataFrame:
    t = pd.read_parquet(RESULTS / f"oof{tag}_{scen}.parquet").sort_values("molecule_id", kind="stable")
    t = t.reset_index(drop=True).assign(sid=lambda d: structure_ids(d).to_numpy().astype(str))
    frag = pd.read_parquet(RESULTS / frag_file, columns=["molecule_id", "sid", "fragw"])
    t = t.merge(frag, on=["molecule_id", "sid"], how="left")
    return t.assign(final=rerank(t["molecule_id"].to_numpy(), t["score"].to_numpy(), t["fragw"].to_numpy()))


def pool_first(t: pd.DataFrame, slots: tuple[int, ...]) -> np.ndarray:
    """Scores (higher = better) for the pool-first layout."""
    out = np.empty(len(t))
    for _, g in t.groupby("molecule_id", sort=False):
        pool = g[g["pool"]].sort_values("final", ascending=False).index.to_list()
        pc = g[~g["pool"]].sort_values("final", ascending=False).index.to_list()
        order, n = [], len(g)
        slot_set = set(slots)
        while pool or pc:
            pos = len(order) + 1
            if pos in slot_set and pc:
                order.append(pc.pop(0))
            elif pool:
                order.append(pool.pop(0))
            else:
                order.append(pc.pop(0))
        out[order] = n - np.arange(n)
    return out


def rrf(t: pd.DataFrame, other: pd.DataFrame, w: float, k: float = 3.0) -> tuple[pd.DataFrame, np.ndarray]:
    a = t[["molecule_id", "sid", "ik14", "hit", "final"]]
    b = other[["molecule_id", "sid", "final"]].rename(columns={"final": "final_b"})
    u = a.merge(b, on=["molecule_id", "sid"], how="left")
    ra = u.groupby("molecule_id")["final"].rank(ascending=False, method="first")
    rb = u.groupby("molecule_id")["final_b"].rank(ascending=False, method="first")
    return u, (1 / (k + ra) + w * (1 / (k + rb)).fillna(0.0)).to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="_oofpool")
    ap.add_argument("--frag", default="frag_oofpool.parquet")
    ap.add_argument("--nodoc-tag", default="_oofnodoc")
    ap.add_argument("--nodoc-frag", default="frag_oofnodoc.parquet")
    args = ap.parse_args()
    ids = np.array(sorted(Split.load(ROOT / "data" / "splits" / f"{HOLD}.npz").truth))
    w_cal = pd.read_parquet(RESULTS / "calibration_weights.parquet").set_index("molecule_id")["weight"].reindex(ids).to_numpy()
    T = {s: deployed(args.tag, args.frag, s) for s in ("S1", "S2")}
    N = {s: deployed(args.nodoc_tag, args.nodoc_frag, s) for s in ("S1", "S2")}
    for s in ("S1", "S2"):
        ans = T[s][T[s]["hit"]]
        print(f"{s}: answers kept {ans['molecule_id'].nunique()} of {len(ids)}, answer in pool {ans['pool'].mean():.3f}")

    def arrays(fn) -> tuple[np.ndarray, np.ndarray]:
        out = []
        for s in ("S1", "S2"):
            t, score = fn(s)
            out.append(rr(t, score, ids).reindex(ids).to_numpy())
        return out[0], out[1]

    ref = arrays(lambda s: (T[s], T[s]["final"].to_numpy()))
    variants = {"deployed": lambda s: (T[s], T[s]["final"].to_numpy())}
    for slots in ((2, 4, 6, 8, 10), (4, 8, 12, 16, 20), (1, 3, 5, 7, 9)):
        variants[f"pool_first{slots}"] = (lambda sl: lambda s: (T[s], pool_first(T[s], sl)))(slots)
    variants["pool_strict"] = lambda s: (T[s], pool_first(T[s], ()))
    for w in (0.2, 0.4, 0.6, 1.0):
        variants[f"rrf_nodoc_w{w}"] = (lambda ww: lambda s: rrf(T[s], N[s], ww))(w)
    rows = []
    for name, fn in variants.items():
        a = arrays(fn)
        lo, hi = paired_ci(a, ref, w_cal, S1_SHARE, ZERO) if name != "deployed" else (0.0, 0.0)
        rows.append(dict(variant=name, plain=predict(*a, np.ones(len(ids)), S1_SHARE, 0.0),
                         calibrated=predict(*a, w_cal, S1_SHARE, ZERO), lo=lo, hi=hi,
                         s1=float(a[0].mean()), s2=float(a[1].mean())))
    res = pd.DataFrame(rows)
    print(res.round(4).to_string(index=False))
    (RESULTS / "eval_layouts.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
