"""Engine 1 + Engine 2 fusion on holdout (plan E8-E9, gate B).

Engine 1: the deployed ranker's OOF dump (cv_docweight.py --dump) reranked by fragments at weight 0.3.
Engine 2: results/e2oof<tag>.parquet (train_engine2.py). Candidates are matched on the metric key
(InChIKey14); per molecule each engine's list is ranked and fused by reciprocal rank,
1/(k + r1) + w/(k + r2), a missing candidate contributing 0 for that engine.

E8 prints how the two engines' per-molecule errors overlap. E9 picks (w, k) on one holdout fold
(cv_docweight folds) and scores the other, so the reported fusion number is out of fold; the paired CI
is against Engine 1 alone. Writes results/fuse_engines<tag>.json.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_candidate_fps import structure_ids  # noqa: E402
from calibrate_cv import paired_ci  # noqa: E402
from cv_docweight import HOLD, OOF_TOP, fold_of, rr  # noqa: E402

from casmi.calibration import documentation_level, predict, tilt_weights  # noqa: E402
from casmi.data import ROOT  # noqa: E402
from casmi.engine2.runtime import E1_TOP, TIE  # noqa: E402
from casmi.fragments import rerank  # noqa: E402
from casmi.splits import Split  # noqa: E402

log = logging.getLogger(__name__)
assert E1_TOP == OOF_TOP, "kernel fusion depth must match the CV dumps"
RESULTS = ROOT / "results"
S1_SHARE = 0.2
WS = (0.0, 0.25, 0.35, 0.5, 0.65, 0.75, 1.0, 1.5, 2.0, 3.0)
KS = (0.1, 0.25, 0.5, 1, 2, 3, 10, 30)


def ranked(t: pd.DataFrame, score: np.ndarray, col: str) -> pd.DataFrame:
    """One row per (molecule, key) with the best rank of that key in the engine's list."""
    t = t.assign(_s=score).sort_values(["molecule_id", "_s"], ascending=[True, False], kind="stable")
    t[col] = t.groupby("molecule_id").cumcount() + 1
    return t.drop_duplicates(["molecule_id", "key"])[["molecule_id", "key", col, "hit"]]


def engine1(tag: str, frag_file: str, scen: str, frag_w: float) -> pd.DataFrame:
    frag = pd.read_parquet(RESULTS / frag_file, columns=["molecule_id", "sid", "fragw"])
    t = pd.read_parquet(RESULTS / f"oof{tag}_{scen}.parquet").sort_values("molecule_id", kind="stable")
    t = t.reset_index(drop=True).assign(sid=lambda d: structure_ids(d).to_numpy().astype(str))
    t = t.merge(frag, on=["molecule_id", "sid"], how="left")
    s = rerank(t["molecule_id"].to_numpy(), t["score"].to_numpy(), t["fragw"].to_numpy(), weight=frag_w)
    return ranked(t.rename(columns={"ik14": "key"}), s, "r1")


def engine2(path: Path, scen: str) -> pd.DataFrame:
    t = pd.read_parquet(path)
    t = t[t["scenario"] == scen].reset_index(drop=True)
    return ranked(t, t["blend"].to_numpy(), "r2")


def joined(e1: pd.DataFrame, e2: pd.DataFrame) -> pd.DataFrame:
    j = e1.merge(e2, on=["molecule_id", "key"], how="outer", suffixes=("_1", "_2"))
    j["hit"] = j["hit_1"].fillna(False).astype(bool) | j["hit_2"].fillna(False).astype(bool)
    return j.drop(columns=["hit_1", "hit_2"]).sort_values("molecule_id", kind="stable").reset_index(drop=True)


def fused(j: pd.DataFrame, w: float, k: float) -> np.ndarray:
    a = np.where(j["r1"].notna(), 1.0 / (k + j["r1"].fillna(0)), 0.0)
    b = np.where(j["r2"].notna(), 1.0 / (k + j["r2"].fillna(0)), 0.0)
    return a + w * b + TIE * np.where(j["r1"].notna(), 1.0 / j["r1"].fillna(1), 0.0)  # as runtime.fuse


def overlap(r1: np.ndarray, r2: np.ndarray) -> dict:
    top1 = lambda x: x >= 1.0 - 1e-9  # noqa: E731
    return {"corr": float(np.corrcoef(r1, r2)[0, 1]), "e1": float(r1.mean()), "e2": float(r2.mean()),
            "oracle_max": float(np.maximum(r1, r2).mean()), "top1_e1_only": int((top1(r1) & ~top1(r2)).sum()),
            "top1_e2_only": int((top1(r2) & ~top1(r1)).sum()), "both_miss": int(((r1 == 0) & (r2 == 0)).sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e1", default="_oofentbag:frag_oofentbag.parquet", help="OOFTAG:FRAGFILE of Engine 1")
    ap.add_argument("--frag-w", type=float, default=0.3)
    ap.add_argument("--tag", default="", help="Engine 2 tag (results/e2oof<tag>.parquet) and output suffix")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ids = np.array(sorted(Split.load(ROOT / "data" / "splits" / f"{HOLD}.npz").truth))
    fit = min(json.loads((RESULTS / "calibration.json").read_text())["fits"], key=lambda f: abs(f["s1_share"] - S1_SHARE))
    recall = pd.read_parquet(RESULTS / f"pubchem_recall_{HOLD}.parquet").set_index("molecule")
    w8 = tilt_weights(documentation_level(recall["rank_sid_pmid_10.0"].where(recall["hit_10.0"]).reindex(ids).to_numpy()),
                      fit["beta"])
    cal = lambda a, m=slice(None): predict(a[0][m], a[1][m], w8[m], S1_SHARE, fit["zero_share"])  # noqa: E731
    tag1, frag_file = args.e1.split(":")
    J = {s: joined(engine1(tag1, frag_file, s, args.frag_w), engine2(RESULTS / f"e2oof{args.tag}.parquet", s))
         for s in ("S1", "S2")}

    def arrays(score_fn, only: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        out = []
        for s in ("S1", "S2"):
            j = J[s] if only is None else J[s][J[s][only].notna()].reset_index(drop=True)  # one engine's own list
            out.append(rr(j, score_fn(j), ids).reindex(ids).to_numpy())
        return tuple(out)

    e1 = arrays(lambda j: -j["r1"].to_numpy(), "r1")
    e2 = arrays(lambda j: -j["r2"].to_numpy(), "r2")
    report = {"e1_calibrated": cal(e1), "e2_calibrated": cal(e2),
              "overlap": {s: overlap(e1[i], e2[i]) for i, s in enumerate(("S1", "S2"))}}
    grid = {(w, k): arrays(lambda j, w=w, k=k: fused(j, w, k)) for w in WS for k in KS}
    report["grid"] = {f"w{w}_k{k}": cal(a) for (w, k), a in grid.items()}
    fold = fold_of(pd.Series(ids))
    oof = [np.zeros(len(ids)), np.zeros(len(ids))]
    picks = {}
    for f in (0, 1):
        tune, test = fold != f, fold == f
        best = max(grid, key=lambda p: cal(grid[p], tune))
        picks[f"fold{f}"] = best
        for i in (0, 1):
            oof[i][test] = grid[best][i][test]
    report["picks"] = {k: f"w{w}_k{kk}" for k, (w, kk) in picks.items()}
    report["fused_oof_calibrated"] = cal(oof)
    report["fused_oof_S1"], report["fused_oof_S2"] = float(oof[0].mean()), float(oof[1].mean())
    report["d_e1_ci"] = paired_ci(tuple(oof), e1, w8, S1_SHARE, fit["zero_share"])
    log.info("E1 %.4f, E2 %.4f, fused OOF %.4f, CI %s, picks %s", report["e1_calibrated"], report["e2_calibrated"],
             report["fused_oof_calibrated"], np.round(report["d_e1_ci"], 4), report["picks"])
    log.info("overlap: %s", report["overlap"])
    best = sorted(report["grid"].items(), key=lambda kv: -kv[1])[:5]
    log.info("best grid points (in sample): %s", [(k, round(v, 4)) for k, v in best])
    (RESULTS / f"fuse_engines{args.tag}.json").write_text(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
