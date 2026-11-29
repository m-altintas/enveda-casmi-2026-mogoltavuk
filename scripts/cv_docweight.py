"""Ranker CV on holdout folds, with and without class-2 documentation weighting in training.

np_examples covers too little of the class-2 documentation profile to be weighted, so the
weighted score is measured on holdout only: holdout molecules are split into two folds; each
fold is scored by a ranker trained on np_examples plus the other fold. Reports S1, S2 and
documentation-weighted S2 (answers inside the PubChem tier), averaged over folds.
Writes results/cv_docweight.csv.
"""

import argparse
import logging
import sys
from pathlib import Path
from zlib import crc32

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from train_ranker import PARAMS, calibration_weights, frame_path, load, training_frame  # noqa: E402

from casmi.data import ROOT  # noqa: E402
from casmi.docweight import doc_weights  # noqa: E402
from casmi.fusion import expected_ranks, library_gate  # noqa: E402
from casmi.ranker import select_features  # noqa: E402
from casmi.scoring import MAX_RANK  # noqa: E402
from casmi.splits import Split  # noqa: E402

log = logging.getLogger(__name__)
HOLD, NP = "holdout_2000_s0", "np_examples"
OOF_TOP = 50  # candidates per molecule kept in the --dump output


def fold_of(ids: pd.Series) -> np.ndarray:
    return np.array([crc32(str(m).encode()) % 2 for m in ids])


def rr(t: pd.DataFrame, score: np.ndarray, ids: np.ndarray) -> pd.Series:
    ranks = expected_ranks(t["molecule_id"].to_numpy(), score, t["hit"].to_numpy())
    return pd.Series(np.where(ranks <= MAX_RANK, 1.0 / ranks, 0.0), index=ranks.index).reindex(ids).fillna(0.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="fpmlp_v1")
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--analogs", action="store_true", help="join the analog-support features")
    ap.add_argument("--entropy", action="store_true", help="join the entropy library and analog features")
    ap.add_argument("--danalogs", action="store_true", help="join the DreaMS analog features")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    ap.add_argument("--leaves", type=int, default=PARAMS["num_leaves"], help="LightGBM num_leaves")
    ap.add_argument("--seed", type=int, default=None, help="LightGBM seed (bagging, feature fraction); default: library default")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="bag rankers over these LightGBM seeds (mean of scores); overrides --seed")
    ap.add_argument("--extra-train", nargs="*", default=[],
                    help="simulation splits whose results/trainframe_<model>_<split>.parquet rows join every fold's training")
    ap.add_argument("--extra-weight", type=float, default=1.0, help="weight multiplier of the --extra-train rows")
    ap.add_argument("--test-model", default=None,
                    help="score the held-out fold with this spectrum model's features (training keeps --model)")
    ap.add_argument("--unweighted-only", action="store_true", help="skip the documentation-weighted runs")
    ap.add_argument("--dump-pool", action="store_true",
                    help="with --dump, also keep every pool candidate (train library or COCONUT) and a `pool` flag")
    ap.add_argument("--dump", action="store_true",
                    help="write the top OOF_TOP out-of-fold ranker scores (unweighted) to results/oof<tag>_<scenario>.parquet")
    ap.add_argument("--calib-beta", type=float, default=None,
                    help="weight training molecules by casmi.calibration tilt weights with this beta")
    ap.add_argument("--drop", nargs="*", default=[], help="feature name prefixes to leave out (e.g. lsid lpmid pop)")
    ap.add_argument("--taus", type=float, nargs="+", default=[2.0, 0.9], help="library gate thresholds")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    target = np.load(ROOT / "data" / "interim" / "doc_target.npz")
    mw = calibration_weights(args.calib_beta) if args.calib_beta is not None else None
    tables = {(n, s): load(n, s, args.model, args.analogs, args.entropy, args.danalogs) for n in (HOLD, NP) for s in ("S1", "S2")}
    test_tables = ({s: load(HOLD, s, args.test_model, args.analogs, args.entropy, args.danalogs) for s in ("S1", "S2")} if args.test_model
                   else {s: tables[HOLD, s] for s in ("S1", "S2")})
    feats = [f for f in select_features(tables[NP, "S2"]) if not f.startswith(tuple(args.drop))]
    log.info("%d features (dropped prefixes: %s)", len(feats), args.drop or "none")
    ids = np.array(sorted(Split.load(ROOT / "data" / "splits" / f"{HOLD}.npz").truth))
    folds = fold_of(pd.Series(ids))
    extra = [pd.read_parquet(frame_path(args.model, n, args.entropy)).assign(src=f"sim{i}")
             for i, n in enumerate(args.extra_train)]
    extra = [e.assign(weight=e["weight"] * args.extra_weight) for e in extra]
    if extra:
        log.info("extra training rows: %d from %d simulation splits", sum(map(len, extra)), len(extra))
    rows, per_mol, oof = [], [], []
    params = {**PARAMS, "num_leaves": args.leaves, **({"seed": args.seed} if args.seed is not None else {})}
    for weighted in ((False,) if args.unweighted_only else (False, True)):
        tg = target if weighted else None
        for k in (0, 1):
            test_ids = ids[folds == k]
            sub = {s: tables[HOLD, s][~tables[HOLD, s]["molecule_id"].isin(test_ids)] for s in ("S1", "S2")}
            tr = pd.concat([
                training_frame({(NP, s): tables[NP, s] for s in ("S1", "S2")}, NP, tg, mw).assign(src="np"),
                training_frame({(HOLD, s): sub[s] for s in ("S1", "S2")}, HOLD, tg, mw).assign(src="ho"),
                *extra,
            ])
            tr = tr.assign(group=tr["src"] + "/" + tr["group"]).sort_values("group", kind="stable")
            ds = lgb.Dataset(tr[feats], label=tr["hit"].astype(int), weight=tr["weight"],
                             group=tr.groupby("group", sort=False).size().to_numpy())
            seeds = args.seeds or [params.get("seed")]
            boosters = [lgb.train({**params, **({"seed": sd} if sd is not None else {})}, ds,
                                  num_boost_round=args.rounds) for sd in seeds]
            for s in ("S1", "S2"):
                t = test_tables[s][test_tables[s]["molecule_id"].isin(test_ids)].reset_index(drop=True)
                base = np.mean([b.predict(t[feats]) for b in boosters], axis=0)
                if args.dump and not weighted:
                    d = t[["molecule_id", "ik14", "part", "row", "lib_key", "lib_smiles", "hit"]].assign(score=base)
                    top = d.groupby("molecule_id")["score"].rank(ascending=False, method="first") <= OOF_TOP
                    if args.dump_pool:  # also every pool candidate: train-library or COCONUT structure
                        npf = t["np"].fillna(-1).astype(int)
                        d = d.assign(pool=(t["lib_key"].notna() | ((npf >= 0) & (npf & 1 > 0))).to_numpy())
                        top = top | d["pool"]
                    oof.append(d[top].assign(scenario=s))
                ans = t[t["hit"]].groupby("molecule_id")[["lsid", "lpmid"]].first().dropna()
                for tau in args.taus:
                    r = rr(t, library_gate(t, base, tau), test_ids)
                    row = dict(train_weighted=weighted, fold=k, gate=tau, scenario=s, mrr=float(r.mean()))
                    if s == "S2":
                        w = doc_weights(ans["lsid"].to_numpy(), ans["lpmid"].to_numpy(), target["lsid"],
                                        target["lpmid"])
                        row["mrr_in_tier_w"] = float(np.average(r.reindex(ans.index), weights=w))
                        per_mol.append(ans.assign(rr=r.reindex(ans.index), train_weighted=weighted, gate=tau))
                    rows.append(row)
            log.info("weighted=%s fold %d done", weighted, k)
    if oof:
        oof = pd.concat(oof, ignore_index=True)
        for s, g in oof.groupby("scenario"):
            g.drop(columns="scenario").to_parquet(ROOT / "results" / f"oof{args.tag}_{s}.parquet", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / f"cv_docweight{args.tag}.csv", index=False)
    pm = pd.concat(per_mol)
    pm.to_csv(ROOT / "results" / f"cv_docweight{args.tag}_molecules.csv")
    pm = pm[(pm["gate"] == 2.0) & ~pm["train_weighted"]]
    band = pd.cut(pm["lsid"], [0, 1.5, 2.5, 3.5, 5, np.inf], include_lowest=True)
    print(pm.groupby([band, pm["lpmid"] > 0], observed=True)["rr"].agg(["mean", "size"]).round(3).to_string())
    print(df.groupby(["train_weighted", "gate", "scenario"])[["mrr", "mrr_in_tier_w"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
