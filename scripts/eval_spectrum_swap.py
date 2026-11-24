"""Calibrated holdout CV of a spectrum-model swap through the deployed pipeline.

Each system is an out-of-fold ranker dump (`cv_docweight.py --dump --tag <tag>`) plus its fragment
scores (`build_fragment_scores.py --tag <tag>`), reranked at each fragment weight. Optionally the
reranked list is reordered within formula groups of the top `--reorder-top` by the model's
embedding score (casmi.forward.formula_reorder). Reports plain and calibrated mix MRR and paired
bootstrap CIs against a reference system. Calibration (beta, zero share) comes from
results/calibration.json at s1 share 0.2.

Example:
    python scripts/eval_spectrum_swap.py --system v1=_oof:frag_oof_p15_h2.parquet:fpdual_v1 \
        --system iso=_oofiso:frag_oofiso.parquet:fpdual_iso_e4 --ref v1 --reorder iso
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
from build_fragment_scores import candidate_smiles  # noqa: E402
from calibrate_cv import paired_ci  # noqa: E402
from cv_docweight import HOLD, rr  # noqa: E402
from iceberg_export import formula  # noqa: E402

from casmi.calibration import documentation_level, predict, tilt_weights  # noqa: E402
from casmi.data import ROOT  # noqa: E402
from casmi.forward import formula_reorder  # noqa: E402
from casmi.fragments import rerank  # noqa: E402
from casmi.splits import Split  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
S1_SHARE = 0.2


def load_system(tag: str, frag_file: str, model: str) -> dict[str, pd.DataFrame]:
    """Per scenario: the OOF table with sid, fragw and the model's emb score, sorted by molecule."""
    frag = pd.read_parquet(RESULTS / frag_file, columns=["molecule_id", "sid", "fragw"])
    cands = pd.read_parquet(RESULTS / f"cands_{model}_{HOLD}.parquet", columns=["molecule", "ik14", "emb"])
    cands = cands.drop_duplicates(["molecule", "ik14"]).rename(columns={"molecule": "molecule_id"})
    out = {}
    for s in ("S1", "S2"):
        t = pd.read_parquet(RESULTS / f"oof{tag}_{s}.parquet")
        t = t.sort_values("molecule_id", kind="stable").reset_index(drop=True)
        t = t.assign(sid=structure_ids(t).to_numpy().astype(str))
        t = t.merge(frag, on=["molecule_id", "sid"], how="left").merge(cands, on=["molecule_id", "ik14"], how="left")
        out[s] = t
    return out


def add_formulas(tables: dict[str, pd.DataFrame], top: int) -> None:
    """Formula column for each molecule's top rows by ranker score (None elsewhere), in place."""
    for t in tables.values():
        top_mask = t.groupby("molecule_id")["score"].rank(ascending=False, method="first") <= top
        sids = t.loc[top_mask, "sid"].unique()
        smiles = dict(zip(sids, candidate_smiles(sids)))
        t["formula"] = None
        t.loc[top_mask, "formula"] = t.loc[top_mask, "sid"].map(lambda x: formula(smiles.get(x)))


def scores(t: pd.DataFrame, frag_w: float, reorder_w: float | None, top: int) -> np.ndarray:
    m = t["molecule_id"].to_numpy()
    s = rerank(m, t["score"].to_numpy(), t["fragw"].to_numpy(), weight=frag_w)
    if reorder_w is not None:
        f = t["formula"].fillna("").to_numpy()
        f = np.where(f == "", t["sid"].to_numpy(), f)  # rows without a formula stay alone
        s = formula_reorder(m, s, f, t["emb"].to_numpy(), weight=reorder_w, top=top)
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--system", action="append", required=True, help="NAME=OOFTAG:FRAGFILE:MODEL")
    ap.add_argument("--ref", required=True, help="reference system for the paired CIs")
    ap.add_argument("--frag-w", type=float, nargs="+", default=[0.3, 0.6])
    ap.add_argument("--reorder", nargs="*", default=[], help="systems to also score with a formula reorder")
    ap.add_argument("--reorder-w", type=float, nargs="+", default=[0.3, 0.5, 1.0])
    ap.add_argument("--reorder-top", type=int, default=40)
    ap.add_argument("--out", default="eval_spectrum_swap.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    ids = np.array(sorted(Split.load(ROOT / "data" / "splits" / f"{HOLD}.npz").truth))
    fit = min(json.loads((RESULTS / "calibration.json").read_text())["fits"], key=lambda f: abs(f["s1_share"] - S1_SHARE))
    recall = pd.read_parquet(RESULTS / f"pubchem_recall_{HOLD}.parquet").set_index("molecule")
    rank = recall["rank_sid_pmid_10.0"].where(recall["hit_10.0"]).reindex(ids).to_numpy()
    w = tilt_weights(documentation_level(rank), fit["beta"])
    zero = fit["zero_share"]

    arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for spec in args.system:
        name, rest = spec.split("=", 1)
        tag, frag_file, model = rest.split(":")
        tables = load_system(tag, frag_file, model)
        if name in args.reorder:
            add_formulas(tables, args.reorder_top)
        variants = [(fw, None) for fw in args.frag_w]
        if name in args.reorder:
            variants += [(fw, rw) for fw in args.frag_w for rw in args.reorder_w]
        for fw, rw in variants:
            key = f"{name}_f{fw}" + (f"_r{rw}" if rw is not None else "")
            arrays[key] = tuple(rr(t, scores(t, fw, rw, args.reorder_top), ids).reindex(ids).to_numpy()
                                for t in (tables["S1"], tables["S2"]))
            log.info("%s done", key)

    rows = {}
    for key, (a1, a2) in arrays.items():
        fw = key.split("_f")[1].split("_")[0]
        ref = arrays[f"{args.ref}_f{fw}"]
        lo, hi = paired_ci((a1, a2), ref, w, S1_SHARE, zero) if key != f"{args.ref}_f{fw}" else (0.0, 0.0)
        rows[key] = dict(plain=predict(a1, a2, np.ones_like(w), S1_SHARE, 0.0), calibrated=predict(a1, a2, w, S1_SHARE, zero),
                         d_ref_lo=lo, d_ref_hi=hi)
    table = pd.DataFrame(rows).T
    print(f"beta={fit['beta']} zero_share={zero} ref={args.ref} (same fragment weight)")
    print(table.round(4).to_string())
    (RESULTS / args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
