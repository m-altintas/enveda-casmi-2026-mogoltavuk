"""Fit the leaderboard-calibrated CV (casmi.calibration) on holdout out-of-fold scores.

Per-molecule reciprocal ranks on holdout_2000_s0 (S1 and S2) for each system that has a public
LB score:

- pop:        documentation-only order of the candidate table (LB 0.110)
- base:       out-of-fold ranker, gate off, no fragment stage (LB 0.302)
- full:       base + the deployed fragment rerank (casmi.fragments.rerank) (LB 0.317)
- nodoc_full: doc-free ranker + the same fragment rerank (LB 0.295)

beta and zero_share are fitted on the `--fit` systems only; the others are held out and their
predicted vs real LB is the test of the calibration. Writes results/calibration.json and
results/calibration_weights.parquet (molecule -> weight) for reuse in other evaluations.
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
from cv_docweight import HOLD, rr  # noqa: E402

from casmi.calibration import documentation_level, fit, predict, tilt_weights  # noqa: E402
from casmi.data import ROOT  # noqa: E402
from casmi.fragments import rerank  # noqa: E402
from casmi.splits import Split  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
LB = {"pop": 0.110, "base": 0.302, "full": 0.317, "nodoc_full": 0.295}
BETAS = np.round(np.arange(0.0, 2.01, 0.02), 2)
ZEROS = np.round(np.arange(0.0, 0.71, 0.005), 3)


def pop_rr(ids: np.ndarray) -> dict[str, pd.Series]:
    out = {}
    for s in ("S1", "S2"):
        t = pd.read_parquet(RESULTS / f"table_{HOLD}_{s}.parquet", columns=["molecule_id", "pop", "hit"])
        t = t.sort_values("molecule_id", kind="stable").reset_index(drop=True)
        out[s] = rr(t, t["pop"].fillna(-1.0).to_numpy(), ids)
    return out


def oof_rr(tag: str, ids: np.ndarray, frag_file: str | None) -> dict[str, pd.Series]:
    out = {}
    frag = pd.read_parquet(RESULTS / frag_file, columns=["molecule_id", "sid", "fragw"]) if frag_file else None
    for s in ("S1", "S2"):
        t = pd.read_parquet(RESULTS / f"oof{tag}_{s}.parquet")
        t = t.sort_values("molecule_id", kind="stable").reset_index(drop=True)
        score = t["score"].to_numpy()
        if frag_file:
            t = t.assign(sid=structure_ids(t).to_numpy().astype(str)).merge(frag, on=["molecule_id", "sid"], how="left")
            score = rerank(t["molecule_id"].to_numpy(), score, t["fragw"].to_numpy())  # deployed stage
        out[s] = rr(t, score, ids)
    return out


def paired_ci(a: tuple, b: tuple, w: np.ndarray, s1: float, zero: float, n: int = 2000,
              seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval of calibrated(a) - calibrated(b), resampling molecules."""
    rng = np.random.default_rng(seed)
    d = (s1 * a[0] + (1 - s1) * a[1]) - (s1 * b[0] + (1 - s1) * b[1])
    stats = []
    for _ in range(n):
        i = rng.integers(0, len(d), len(d))
        stats.append((1 - zero) * np.average(d[i], weights=w[i]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit", nargs="+", default=["pop", "full"], help="systems whose LB scores are fitted")
    ap.add_argument("--s1-share", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    ap.add_argument("--extra", nargs="*", default=[],
                    help="more systems to score, NAME=OOFTAG[:FRAGFILE] (e.g. cal=_oofcal0.5:frag_oofcal0.5.parquet)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ids = np.array(sorted(Split.load(ROOT / "data" / "splits" / f"{HOLD}.npz").truth))
    systems = {
        "pop": pop_rr(ids),
        "base": oof_rr("_oof", ids, None),
        "full": oof_rr("_oof", ids, "frag_oof_p15_h2.parquet"),  # deployed: depths 1-2, 15 ppm, H shift 2
        "nodoc_full": oof_rr("_oofnodoc", ids, "frag_oofnodoc.parquet"),
    }
    for spec in args.extra:
        name, rest = spec.split("=", 1)
        tag, _, frag_file = rest.partition(":")
        systems[name] = oof_rr(tag, ids, frag_file or None)
    arrays = {k: (v["S1"].reindex(ids).to_numpy(), v["S2"].reindex(ids).to_numpy()) for k, v in systems.items()}
    recall = pd.read_parquet(RESULTS / f"pubchem_recall_{HOLD}.parquet").set_index("molecule")
    rank = recall["rank_sid_pmid_10.0"].where(recall["hit_10.0"]).reindex(ids).to_numpy()
    x = documentation_level(rank)
    report = {"lb": LB, "fit_on": args.fit, "fits": []}
    for s1 in args.s1_share:
        cal = fit(arrays, {k: LB[k] for k in args.fit}, x, s1, BETAS, ZEROS)
        w = tilt_weights(x, cal.beta)
        pred = {k: predict(*arrays[k], w, s1, cal.zero_share) for k in arrays}
        plain = {k: predict(*arrays[k], np.ones_like(w), s1, 0.0) for k in arrays}
        ess = float(w.sum() ** 2 / (w ** 2).sum())
        report["fits"].append(dict(s1_share=s1, beta=cal.beta, zero_share=cal.zero_share, sse=cal.sse, ess=ess,
                                   predicted=pred, plain_cv=plain))
        log.info("s1 %.1f: beta %.2f zero %.3f ess %.0f", s1, cal.beta, cal.zero_share, ess)
        print(f"\ns1_share={s1}  beta={cal.beta}  zero_share={cal.zero_share}  effective n={ess:.0f}")
        table = pd.DataFrame({"plain_cv": plain, "calibrated": pred, "lb": pd.Series(LB)})
        ci = {k: paired_ci(arrays[k], arrays["full"], w, s1, cal.zero_share) for k in arrays if k != "full"}
        table["d_full_lo"], table["d_full_hi"] = pd.Series({k: v[0] for k, v in ci.items()}), pd.Series({k: v[1] for k, v in ci.items()})
        print(table.round(3).to_string())
    (RESULTS / "calibration.json").write_text(json.dumps(report, indent=2))
    mid = min(report["fits"], key=lambda f: abs(f["s1_share"] - 0.2))
    pd.DataFrame({"molecule_id": ids, "doc_level": x, "weight": tilt_weights(x, mid["beta"])}).to_parquet(
        RESULTS / "calibration_weights.parquet", index=False)


if __name__ == "__main__":
    main()
