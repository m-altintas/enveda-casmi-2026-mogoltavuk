"""Where does the Engine 2 fusion gain sit? (E11, CV->LB gap)

Decomposes the calibrated gain of the deployed fusion (w 0.5, k 0.5) over Engine 1 by scenario and by
documentation level of the answer, and reports how much of it the documentation tilt (beta) creates.
Writes results/diagnose_fusion_gap.json.
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from cv_docweight import HOLD, rr  # noqa: E402
from fuse_engines import RESULTS, S1_SHARE, engine1, engine2, fused, joined  # noqa: E402

from casmi.calibration import documentation_level, predict, tilt_weights  # noqa: E402
from casmi.data import ROOT  # noqa: E402
from casmi.splits import Split  # noqa: E402

log = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ids = np.array(sorted(Split.load(ROOT / "data" / "splits" / f"{HOLD}.npz").truth))
    fits = json.loads((RESULTS / "calibration.json").read_text())["fits"]
    fit = min(fits, key=lambda f: abs(f["s1_share"] - S1_SHARE))
    recall = pd.read_parquet(RESULTS / f"pubchem_recall_{HOLD}.parquet").set_index("molecule")
    x = documentation_level(recall["rank_sid_pmid_10.0"].where(recall["hit_10.0"]).reindex(ids).to_numpy())
    J = {s: joined(engine1("_oofentbag", "frag_oofentbag.parquet", s, 0.3), engine2(RESULTS / "e2oof.parquet", s))
         for s in ("S1", "S2")}

    def arrays(fn, only=None):
        out = []
        for s in ("S1", "S2"):
            j = J[s] if only is None else J[s][J[s][only].notna()].reset_index(drop=True)
            out.append(rr(j, fn(j), ids).reindex(ids).to_numpy())
        return out

    e1 = arrays(lambda j: -j["r1"].to_numpy(), "r1")
    e2 = arrays(lambda j: -j["r2"].to_numpy(), "r2")
    fu = arrays(lambda j: fused(j, 0.5, 0.5))
    rep = {"beta": fit["beta"], "zero": fit["zero_share"]}
    for beta in (0.0, 0.11, fit["beta"], 0.33, 0.44):
        w = tilt_weights(x, beta)
        rep[f"beta{beta}"] = {n: predict(a[0], a[1], w, S1_SHARE, fit["zero_share"]) for n, a in
                              (("e1", e1), ("e2", e2), ("fused", fu))}
    w = tilt_weights(x, fit["beta"])
    mix = lambda a: S1_SHARE * a[0] + (1 - S1_SHARE) * a[1]  # noqa: E731
    d = mix(fu) - mix(e1)
    q = pd.qcut(x, 5, labels=False, duplicates="drop")
    bins = []
    for b in np.unique(q):
        m = q == b
        bins.append({"bin": int(b), "x_mean": float(x[m].mean()), "n": int(m.sum()), "weight_share": float(w[m].sum() / w.sum()),
                     "e1": float(mix(e1)[m].mean()), "e2": float(mix(e2)[m].mean()), "gain": float(d[m].mean()),
                     "gain_contrib": float((w[m] * d[m]).sum() / w.sum()),
                     "gain_S1": float((fu[0] - e1[0])[m].mean()), "gain_S2": float((fu[1] - e1[1])[m].mean())})
    rep["bins"] = bins
    rep["gain_plain"] = float(d.mean())
    rep["gain_weighted"] = float(np.average(d, weights=w))
    rep["ess"] = float(w.sum() ** 2 / (w ** 2).sum())
    for s1 in (0.1, 0.2, 0.3, 0.5):
        f = min(fits, key=lambda f: abs(f["s1_share"] - s1))
        ww = tilt_weights(x, f["beta"])
        rep[f"s1_{s1}"] = {n: predict(a[0], a[1], ww, s1, f["zero_share"]) for n, a in (("e1", e1), ("fused", fu))}
    (RESULTS / "diagnose_fusion_gap.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
