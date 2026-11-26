"""Gated Engine 1 + Engine 2 fusion (E11).

Per-molecule fusion weight w = w_hi if a confidence signal is above its fold-tuned threshold, else
w_lo. Signals use only what the kernel has at run time: Engine 2's top `pv` probability, the margin of
Engine 1's ranker score, and whether the two engines agree on the top key. (w_lo, w_hi, threshold) is
picked on one holdout fold and scored on the other, under the refit calibration (refit_calibration.py,
s1 0.2, all seven LB points). Writes results/eval_gated_fusion.json.
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_candidate_fps import structure_ids  # noqa: E402
from cv_docweight import HOLD, fold_of, rr  # noqa: E402
from fuse_engines import RESULTS, joined, ranked  # noqa: E402
from refit_calibration import predict  # noqa: E402

from casmi.calibration import documentation_level, tilt_weights  # noqa: E402
from casmi.data import ROOT  # noqa: E402
from casmi.engine2.runtime import TIE  # noqa: E402
from casmi.fragments import rerank  # noqa: E402
from casmi.splits import Split  # noqa: E402

log = logging.getLogger(__name__)
S1 = 0.2
WS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 2.0)
QS = (0.2, 0.4, 0.5, 0.6, 0.8)


def tables(scen: str) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    frag = pd.read_parquet(RESULTS / "frag_oofentbag.parquet", columns=["molecule_id", "sid", "fragw"])
    t = pd.read_parquet(RESULTS / f"oof_oofentbag_{scen}.parquet").sort_values("molecule_id", kind="stable")
    t = t.reset_index(drop=True).assign(sid=lambda d: structure_ids(d).to_numpy().astype(str))
    t = t.merge(frag, on=["molecule_id", "sid"], how="left")
    s = rerank(t["molecule_id"].to_numpy(), t["score"].to_numpy(), t["fragw"].to_numpy(), weight=0.3)
    top2 = t.assign(_s=s).groupby("molecule_id")["score"].apply(lambda v: np.sort(v.to_numpy())[::-1][:2])
    margin = top2.apply(lambda v: v[0] - v[1] if len(v) > 1 else 10.0)
    e1 = ranked(t.rename(columns={"ik14": "key"}), s, "r1")
    e2t = pd.read_parquet(RESULTS / "e2oof.parquet")
    e2t = e2t[e2t["scenario"] == scen].reset_index(drop=True)
    pv_top = e2t.groupby("molecule_id")["pv"].max()
    e2 = ranked(e2t, e2t["blend"].to_numpy(), "r2")
    return joined(e1, e2), margin, pv_top


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ids = np.array(sorted(Split.load(ROOT / "data" / "splits" / f"{HOLD}.npz").truth))
    recall = pd.read_parquet(RESULTS / f"pubchem_recall_{HOLD}.parquet").set_index("molecule")
    out_mask = ~recall["hit_10.0"].reindex(ids).fillna(False).to_numpy().astype(bool)
    x = documentation_level(recall["rank_sid_pmid_10.0"].where(recall["hit_10.0"]).reindex(ids).to_numpy())
    refit = json.loads((RESULTS / "refit_calibration.json").read_text())["fits"]
    f = next(f for f in refit if f["s1"] == S1 and len(f["fit_on"]) == 7)
    wi = tilt_weights(x, f["beta"])
    cal = lambda a, m=slice(None): predict((a[0][m], a[1][m]), wi[m], out_mask[m], S1, f["alpha"], f["zero"])  # noqa: E731
    J, sig = {}, {}
    for s in ("S1", "S2"):
        j, margin, pv_top = tables(s)
        top1 = j.sort_values("r1").drop_duplicates("molecule_id").set_index("molecule_id")["key"]
        top2 = j.sort_values("r2").drop_duplicates("molecule_id").set_index("molecule_id")["key"]
        agree = (top1.reindex(ids) == top2.reindex(ids)).astype(float)
        J[s] = j
        sig[s] = {"pv_top": pv_top.reindex(ids).fillna(0).to_numpy(), "e1_margin": -margin.reindex(ids).fillna(0).to_numpy(),
                  "disagree": 1 - agree.to_numpy()}

    def arrays(signal: str | None, w_lo: float, w_hi: float, q: float, k: float = 0.5):
        out = []
        for s in ("S1", "S2"):
            j = J[s]
            if signal is None:
                wm = pd.Series(w_lo, index=ids)
            else:
                v = sig[s][signal]
                wm = pd.Series(np.where(v > np.quantile(v, q), w_hi, w_lo), index=ids)
            w = wm.reindex(j["molecule_id"]).to_numpy()
            a = np.where(j["r1"].notna(), 1.0 / (k + j["r1"].fillna(0)), 0.0)
            b = np.where(j["r2"].notna(), 1.0 / (k + j["r2"].fillna(0)), 0.0)
            sc = a + w * b + TIE * np.where(j["r1"].notna(), 1.0 / j["r1"].fillna(1), 0.0)
            out.append(rr(j, sc, ids).reindex(ids).to_numpy())
        return out

    fold = np.asarray(fold_of(pd.Series(ids)))
    rep = {"calibration": {k: f[k] for k in ("beta", "alpha", "zero")}}
    base = {w: arrays(None, w, w, 0) for w in WS}
    rep["plain_w"] = {str(w): cal(a) for w, a in base.items()}
    for signal in ("pv_top", "e1_margin", "disagree"):
        grid = {(lo, hi, q): arrays(signal, lo, hi, q) for lo in WS for hi in WS for q in QS if hi > lo}
        oof = [np.zeros(len(ids)), np.zeros(len(ids))]
        picks = []
        for fo in (0, 1):
            tune = fold != fo
            best = max(grid, key=lambda p: cal(grid[p], tune))
            picks.append(best)
            for i in (0, 1):
                oof[i][fold == fo] = grid[best][i][fold == fo]
        ref = base[0.5]
        d = (S1 * oof[0] + (1 - S1) * oof[1]) - (S1 * ref[0] + (1 - S1) * ref[1])
        rep[signal] = {"oof_cal": cal(oof), "picks": [list(p) for p in picks], "S1": float(oof[0].mean()),
                       "S2": float(oof[1].mean()), "plain_gain_vs_w05": float(d.mean()),
                       "in_window_gain_vs_w05": float(d[~out_mask].mean()), "out_gain_vs_w05": float(d[out_mask].mean()),
                       "top_in_sample": sorted(((round(cal(a), 4), list(p)) for p, a in grid.items()), reverse=True)[:5]}
        log.info("%s: OOF cal %.4f picks %s, gain vs w0.5 in-window %+.4f out %+.4f", signal, rep[signal]["oof_cal"],
                 picks, rep[signal]["in_window_gain_vs_w05"], rep[signal]["out_gain_vs_w05"])
    log.info("constant w: %s", {k: round(v, 4) for k, v in rep["plain_w"].items()})
    (RESULTS / "eval_gated_fusion.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
