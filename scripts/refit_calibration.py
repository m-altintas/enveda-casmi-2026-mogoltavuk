"""Refit the LB calibration with a free weight for out-of-window answers (E11).

The original calibration (calibrate_cv.py) tilts holdout molecules by the documentation level of the
answer; answers outside the PubChem window all sit at the floor level and so get the largest weight.
Every system it was fitted on scored ~0 there, so that weight was never tested. Engine 2 is the first
system that scores there, and its CV gain did not reach the LB. Here out-of-window molecules carry a
separate share `alpha` of the reachable test, fitted together with beta and zero_share on every public
LB result that has a holdout OOF counterpart. Writes results/refit_calibration.json.
"""

import itertools
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from calibrate_cv import oof_rr, pop_rr  # noqa: E402
from cv_docweight import HOLD, rr  # noqa: E402
from fuse_engines import RESULTS, engine1, engine2, fused, joined  # noqa: E402

from casmi.calibration import documentation_level, tilt_weights  # noqa: E402
from casmi.data import ROOT  # noqa: E402
from casmi.splits import Split  # noqa: E402

log = logging.getLogger(__name__)
LB = {"pop": 0.110, "base": 0.302, "full": 0.317, "nodoc_full": 0.295, "v12": 0.354, "v13": 0.373, "v14": 0.376, "e2only": 0.336}


def fused_rr(ids: np.ndarray, w: float, k: float, e2only: bool = False) -> tuple[np.ndarray, np.ndarray]:
    out = []
    for s in ("S1", "S2"):
        j = joined(engine1("_oofentbag", "frag_oofentbag.parquet", s, 0.3), engine2(RESULTS / "e2oof.parquet", s))
        if e2only:
            j = j[j["r2"].notna()].reset_index(drop=True)
            out.append(rr(j, -j["r2"].to_numpy(), ids).reindex(ids).to_numpy())
        else:
            out.append(rr(j, fused(j, w, k), ids).reindex(ids).to_numpy())
    return tuple(out)


def e1_rr(ids, tag, frag, w):
    out = []
    for s in ("S1", "S2"):
        e = engine1(tag, frag, s, w)
        out.append(rr(e, -e["r1"].to_numpy(), ids).reindex(ids).to_numpy())
    return tuple(out)


def predict(a, w_in, out_mask, s1, alpha, zero):
    mix = s1 * a[0] + (1 - s1) * a[1]
    inside = np.average(mix[~out_mask], weights=w_in[~out_mask])
    outside = mix[out_mask].mean()
    return (1 - zero) * ((1 - alpha) * inside + alpha * outside)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ids = np.array(sorted(Split.load(ROOT / "data" / "splits" / f"{HOLD}.npz").truth))
    recall = pd.read_parquet(RESULTS / f"pubchem_recall_{HOLD}.parquet").set_index("molecule")
    hit = recall["hit_10.0"].reindex(ids).fillna(False).to_numpy().astype(bool)
    x = documentation_level(recall["rank_sid_pmid_10.0"].where(recall["hit_10.0"]).reindex(ids).to_numpy())
    out_mask = ~hit
    as_arr = lambda d: (d["S1"].reindex(ids).to_numpy(), d["S2"].reindex(ids).to_numpy())  # noqa: E731
    S = {"pop": as_arr(pop_rr(ids)), "base": as_arr(oof_rr("_oof", ids, None)),
         "full": as_arr(oof_rr("_oof", ids, "frag_oof_p15_h2.parquet")),
         "nodoc_full": as_arr(oof_rr("_oofnodoc", ids, "frag_oofnodoc.parquet")),
         "v12": e1_rr(ids, "_oofmfp_fpnetabo2sim3t", "frag_oofmfp_fpnetabo2sim3t.parquet", 0.3),
         "v13": e1_rr(ids, "_oofentbag", "frag_oofentbag.parquet", 0.3),
         "v14": fused_rr(ids, 0.5, 0.5), "e2only": fused_rr(ids, 0, 0, e2only=True)}
    extra = {}
    for w in (0.1, 0.25, 0.35, 1.0):
        extra[f"fuse_w{w}"] = fused_rr(ids, w, 0.5)
    rep = {"out_of_window_n": int(out_mask.sum()),
           "out_of_window_rr": {k: float((0.2 * a[0] + 0.8 * a[1])[out_mask].mean()) for k, a in {**S, **extra}.items()},
           "in_window_rr": {k: float((0.2 * a[0] + 0.8 * a[1])[~out_mask].mean()) for k, a in {**S, **extra}.items()},
           "fits": []}
    betas, alphas, zeros = np.arange(0, 1.01, 0.02), np.arange(0, 0.61, 0.01), np.arange(0, 0.61, 0.01)
    for s1, fit_on in itertools.product((0.1, 0.2, 0.3), (list(LB), [k for k in LB if k not in ("v14", "e2only")], [k for k in LB if k != "e2only"])):
        best = None
        for b in betas:
            wi = tilt_weights(x, b)
            P = {k: (np.average((s1 * S[k][0] + (1 - s1) * S[k][1])[~out_mask], weights=wi[~out_mask]),
                     (s1 * S[k][0] + (1 - s1) * S[k][1])[out_mask].mean()) for k in LB}
            for al in alphas:
                for z in zeros:
                    sse = sum(((1 - z) * ((1 - al) * P[k][0] + al * P[k][1]) - LB[k]) ** 2 for k in fit_on)
                    if best is None or sse < best[0]:
                        best = (sse, b, al, z)
        sse, b, al, z = best
        wi = tilt_weights(x, b)
        pred = {k: predict(a, wi, out_mask, s1, al, z) for k, a in {**S, **extra}.items()}
        rep["fits"].append({"s1": s1, "fit_on": fit_on, "beta": float(b), "alpha": float(al), "zero": float(z),
                            "rmse": float(np.sqrt(sse / len(fit_on))), "pred": pred})
        log.info("s1 %.1f fit_on %d: beta %.2f alpha %.2f zero %.2f rmse %.4f | %s", s1, len(fit_on), b, al, z,
                 np.sqrt(sse / len(fit_on)), {k: round(v, 3) for k, v in pred.items()})
    (RESULTS / "refit_calibration.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("out_of_window_n", "out_of_window_rr", "in_window_rr")}, indent=1))


if __name__ == "__main__":
    main()
