"""Engine 2 rankers and holdout CV (plan E7, gate A).

Rankers as in the engine: prvsiyan's HGB bag on Xpv (priors 0.30/0.60 x seeds 0-3, pv.CFG.GBM) and the
second HGB bag on Xours (priors 0.35/0.55 x seeds 0-1, engine.RANK.GBM, the core's runtime seeds), sample
weight w1 on S1 rows and 1 - w1 on S2 rows; per molecule the within-molecule rank blend 0.88 pv + 0.12 ours
(engine.blend_scores). Holdout molecules are split into the cv_docweight folds; each fold is scored by
rankers trained on np_examples, the simulation shards and the other fold.

Reports plain and calibrated MRR (calibration.json at s1 share 0.2, as eval_spectrum_swap.py) and writes
results/e2oof<tag>.parquet (molecule_id, key, scenario, pv, ours, blend, hit) and results/e2rr<tag>.npz
(ids, rr_s1, rr_s2) for the fusion step.
"""

import argparse
import json
import logging
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from calibrate_cv import paired_ci  # noqa: E402
from cv_docweight import HOLD, NP, fold_of  # noqa: E402

from casmi.calibration import documentation_level, predict, tilt_weights  # noqa: E402
from casmi.data import ROOT  # noqa: E402
from casmi.fusion import expected_ranks  # noqa: E402
from casmi.scoring import MAX_RANK  # noqa: E402
from casmi.splits import Split  # noqa: E402

sys.modules.setdefault("pv_fp", types.SimpleNamespace(molecule_logits=lambda *a, **k: None))
from casmi.engine2 import engine as E  # noqa: E402
from casmi.engine2 import pv  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
S1_SHARE = 0.2
PV_PRIORS, PV_SEEDS = (0.30, 0.60), (0, 1, 2, 3)
OURS_PRIORS, OURS_SEEDS = (0.35, 0.55), (0, 1)
W_PV = 0.88


def load_rows(name: str) -> dict:
    z = np.load(RESULTS / f"e2rows_{name}.npz", allow_pickle=True)
    return {k: z[k] for k in ("Xpv", "Xours", "Y", "S", "mol", "key")}


def concat(parts: list[dict]) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def subset(rows: dict, mask: np.ndarray) -> dict:
    return {k: v[mask] for k, v in rows.items()}


def fit_bag(X, Y, S, priors, seeds, gbm) -> list:
    return [E._hgb(X, Y, np.where(S == 0, w, 1.0 - w), sd, gbm) for w in priors for sd in seeds]


def bag_score(models: list, X: np.ndarray) -> np.ndarray:
    return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)


def blend(df: pd.DataFrame) -> np.ndarray:
    """engine.blend_scores per (scenario, molecule)."""
    out = np.zeros(len(df))
    for _, idx in df.groupby(["scenario", "molecule_id"], sort=False).indices.items():
        a, b = {0: df["pv"].to_numpy()[idx]}, {0: df["ours"].to_numpy()[idx]}
        out[idx] = E.blend_scores(a, b, W_PV)[0]
    return out


def rr_arrays(oof: pd.DataFrame, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    res = []
    for scen in ("S1", "S2"):
        t = oof[oof["scenario"] == scen].sort_values("molecule_id", kind="stable")
        ranks = expected_ranks(t["molecule_id"].to_numpy(), t["blend"].to_numpy(), t["hit"].to_numpy())
        rr = pd.Series(np.where(ranks <= MAX_RANK, 1.0 / ranks, 0.0), index=ranks.index)
        res.append(rr.reindex(ids).fillna(0.0).to_numpy())
    return res[0], res[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sims", nargs="+", default=["sim3000_s1_k0", "sim3000_s1_k1", "sim3000_s1_k2"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--ref-rr", default=None, help="npz (ids, rr_s1, rr_s2) of a reference system for a paired CI")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    hold = load_rows(HOLD)
    base = concat([load_rows(NP)] + [load_rows(s) for s in args.sims])
    ids = np.array(sorted(Split.load(ROOT / "data" / "splits" / f"{HOLD}.npz").truth))
    fold = dict(zip(ids, fold_of(pd.Series(ids))))
    hold_fold = np.array([fold[m] for m in hold["mol"]])
    parts = []
    for k in (0, 1):
        start = time.time()
        tr = concat([base, subset(hold, hold_fold != k)])
        te = subset(hold, hold_fold == k)
        pvm = fit_bag(tr["Xpv"], tr["Y"], tr["S"], PV_PRIORS, PV_SEEDS, pv.CFG.GBM)
        ours = fit_bag(tr["Xours"], tr["Y"], tr["S"], OURS_PRIORS, OURS_SEEDS, E.RANK.GBM)
        parts.append(pd.DataFrame({"molecule_id": te["mol"], "key": te["key"],
                                   "scenario": np.where(te["S"] == 0, "S1", "S2"), "pv": bag_score(pvm, te["Xpv"]),
                                   "ours": bag_score(ours, te["Xours"]), "hit": te["Y"].astype(bool)}))
        log.info("fold %d: %d training rows, %d test rows (%.0fs)", k, len(tr["Y"]), len(te["Y"]), time.time() - start)
    oof = pd.concat(parts, ignore_index=True)
    oof["blend"] = blend(oof)
    oof.to_parquet(RESULTS / f"e2oof{args.tag}.parquet", index=False)
    a1, a2 = rr_arrays(oof, ids)
    np.savez(RESULTS / f"e2rr{args.tag}.npz", ids=ids, rr_s1=a1, rr_s2=a2)

    fit = min(json.loads((RESULTS / "calibration.json").read_text())["fits"], key=lambda f: abs(f["s1_share"] - S1_SHARE))
    recall = pd.read_parquet(RESULTS / f"pubchem_recall_{HOLD}.parquet").set_index("molecule")
    w = tilt_weights(documentation_level(recall["rank_sid_pmid_10.0"].where(recall["hit_10.0"]).reindex(ids).to_numpy()), fit["beta"])
    report = {"S1": float(a1.mean()), "S2": float(a2.mean()),
              "plain_mix": predict(a1, a2, np.ones_like(w), S1_SHARE, 0.0),
              "calibrated": predict(a1, a2, w, S1_SHARE, fit["zero_share"])}
    for name in ("pv", "ours"):  # each ranker alone, for the record
        o = oof.assign(blend=oof[name])
        b1, b2 = rr_arrays(o, ids)
        report[f"{name}_alone_calibrated"] = predict(b1, b2, w, S1_SHARE, fit["zero_share"])
    if args.ref_rr:
        r = np.load(RESULTS / args.ref_rr)
        report["d_ref_ci"] = paired_ci((a1, a2), (r["rr_s1"], r["rr_s2"]), w, S1_SHARE, fit["zero_share"])
    log.info("Engine 2 holdout CV: %s", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in report.items()})
    (RESULTS / f"e2cv{args.tag}.json").write_text(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
