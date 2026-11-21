"""Value of ICEBERG forward-model similarity on the leak-free holdout molecules.

Starts from the deployed system (out-of-fold ranker + fragment rerank, `full` in calibrate_cv.py),
then reranks each molecule's top `--top` rows by z(score) + w * z(ICEBERG cosine) with
casmi.fragments.rerank. Molecules without a supported spectrum (NaN cosine) are unchanged.

Reports, for each feature and weight, the plain and calibrated mix (0.2 S1 + 0.8 S2) on the
molecules whose answer is not in MassSpecGym (ICEBERG's training set), with a paired bootstrap
95% CI against w = 0, on all clean molecules and on the ones ICEBERG could score.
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
from cv_docweight import rr  # noqa: E402

from casmi.calibration import predict  # noqa: E402
from casmi.data import ROOT  # noqa: E402
from casmi.fragments import rerank  # noqa: E402

RESULTS = ROOT / "results"
S1_SHARE = 0.2
FEATURES = ("ice_cos", "ice_cos_sqrt", "ice_cos_max")
WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)


def scenario_scores(scen: str, ice: pd.DataFrame, frag_file: str, top: int) -> tuple[pd.DataFrame, np.ndarray]:
    t = pd.read_parquet(RESULTS / f"oof_oof_{scen}.parquet").sort_values("molecule_id", kind="stable")
    t = t.reset_index(drop=True).assign(sid=lambda d: structure_ids(d).to_numpy().astype(str))
    frag = pd.read_parquet(RESULTS / frag_file, columns=["molecule_id", "sid", "fragw"])
    t = t.merge(frag, on=["molecule_id", "sid"], how="left").merge(ice, on=["molecule_id", "sid"], how="left")
    base = rerank(t["molecule_id"].to_numpy(), t["score"].to_numpy(), t["fragw"].to_numpy())
    return t, base


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ice", default="iceberg__oof_clean_top20.parquet")
    ap.add_argument("--frag", default="frag_oof_p15_h2.parquet")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()
    ice = pd.read_parquet(RESULTS / args.ice)
    ids = np.array(sorted(ice["molecule_id"].unique()))
    scored = np.array(sorted(ice.loc[ice["ice_cos"].notna(), "molecule_id"].unique()))
    cal = pd.read_parquet(RESULTS / "calibration_weights.parquet").set_index("molecule_id")["weight"]
    tabs = {s: scenario_scores(s, ice, args.frag, args.top) for s in ("S1", "S2")}

    def rrs(feature: str, w: float) -> tuple[np.ndarray, np.ndarray]:
        out = []
        for s in ("S1", "S2"):
            t, base = tabs[s]
            score = base if w == 0 else rerank(t["molecule_id"].to_numpy(), base, t[feature].to_numpy(), w, args.top)
            out.append(rr(t, score, ids).reindex(ids).to_numpy())
        return out[0], out[1]

    ref = rrs(FEATURES[0], 0.0)
    rows = []
    for subset, sel in (("clean", np.ones(len(ids), bool)), ("scored", np.isin(ids, scored))):
        w_cal = cal.reindex(ids[sel]).fillna(1.0).to_numpy()
        r0 = (ref[0][sel], ref[1][sel])
        for f in FEATURES:
            for w in WEIGHTS:
                a = rrs(f, w)
                a = (a[0][sel], a[1][sel])
                lo, hi = paired_ci(a, r0, w_cal, S1_SHARE, 0.0) if w else (0.0, 0.0)
                rows.append(dict(subset=subset, n=int(sel.sum()), feature=f, w=w,
                                 plain=predict(*a, np.ones(sel.sum()), S1_SHARE, 0.0),
                                 calibrated=predict(*a, w_cal, S1_SHARE, 0.0),
                                 d_cal_lo=lo, d_cal_hi=hi))
    res = pd.DataFrame(rows)
    print(res.round(4).to_string(index=False))
    out = RESULTS / f"eval_{Path(args.ice).stem}.json"
    out.write_text(json.dumps(res.to_dict("records"), indent=1))


if __name__ == "__main__":
    main()
