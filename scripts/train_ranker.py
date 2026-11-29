"""Train the LambdaRank candidate ranker on one CV split, evaluate on the other.

Each molecule appears twice in training, once as S1 (its library spectra withheld as in class 1)
and once as S2 (all its spectra withheld, class 2), weighted MIX_S1 : 1 - MIX_S1. Molecules
whose answer is not among the candidates carry no ranking signal and are dropped from training
but still count as 0 in evaluation.

Writes results/ranker_<tag>.json, models/ranker_<tag>_<train split>.txt and the deployment
model models/ranker_<tag>_all.txt (trained on both splits).
"""

import argparse
import json
import logging

import lightgbm as lgb
import numpy as np
import pandas as pd

from casmi.data import ROOT
from casmi.docweight import doc_weights
from casmi.fusion import expected_ranks, mrr_from_ranks
from casmi.ranker import ANALOG, DANALOG, ENTROPY, SPECTRAL_MODEL, add_features, select_features, subsample
from casmi.splits import Split

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
SPLITS = ROOT / "data" / "splits"
NAMES = ("np_examples", "holdout_2000_s0")
MIX_S1 = 0.2
PARAMS = dict(
    objective="lambdarank", metric="map", eval_at=[25], learning_rate=0.05, num_leaves=31,
    min_data_in_leaf=50, feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
    lambdarank_truncation_level=30, verbose=-1,
)


def frame_path(model: str | None, name: str, entropy: bool = False, danalogs: bool = False):
    """Precomputed simulation training rows (build_sim_frames.py)."""
    return RESULTS / f"trainframe_{model}{'_ent' if entropy else ''}{'_dana' if danalogs else ''}_{name}.parquet"


def load(name: str, scenario: str, model: str | None, analogs: bool = False, entropy: bool = False,
         danalogs: bool = False) -> pd.DataFrame:
    t = pd.read_parquet(RESULTS / f"table_{name}_{scenario}.parquet")
    if entropy:
        ent = pd.read_parquet(RESULTS / f"entfeat_{name}_{scenario}.parquet")
        t = t.drop(columns=list(ENTROPY), errors="ignore").merge(ent, on=["molecule_id", "ik14"], how="left")
    if analogs:
        ana = pd.read_parquet(RESULTS / f"analog_{name}_{scenario}.parquet").drop_duplicates(["molecule_id", "ik14"])
        t = t.drop(columns=list(ANALOG), errors="ignore").merge(ana, on=["molecule_id", "ik14"], how="left")
    if danalogs:
        dana = pd.read_parquet(RESULTS / f"danalog_{name}_{scenario}.parquet").drop_duplicates(["molecule_id", "ik14"])
        t = t.drop(columns=list(DANALOG), errors="ignore").merge(dana, on=["molecule_id", "ik14"], how="left")
    if model:
        fp = pd.read_parquet(RESULTS / f"cands_{model}_{name}.parquet")
        fp = fp[["molecule", "ik14"] + [c for c in SPECTRAL_MODEL if c in fp]]
        t = t.drop(columns=list(SPECTRAL_MODEL), errors="ignore").merge(
            fp.rename(columns={"molecule": "molecule_id"}), on=["molecule_id", "ik14"], how="left"
        )
    t = t.sort_values("molecule_id", kind="stable").reset_index(drop=True)
    return add_features(t)


def s2_doc_weights(t: pd.DataFrame, target) -> pd.Series:
    """Per-molecule casmi.docweight weights for S2 rows (answers outside the tier get 1)."""
    ans = t[t["hit"]].groupby("molecule_id")[["lsid", "lpmid"]].first().dropna()
    w = pd.Series(doc_weights(ans["lsid"].to_numpy(), ans["lpmid"].to_numpy(), target["lsid"], target["lpmid"]),
                  index=ans.index)
    return t["molecule_id"].map(w).fillna(1.0)


def calibration_weights(beta: float) -> pd.Series:
    """casmi.calibration tilt weights for the molecules of every CV split (molecule -> weight)."""
    from casmi.calibration import documentation_level, tilt_weights

    rec = pd.concat([pd.read_parquet(RESULTS / f"pubchem_recall_{n}.parquet") for n in NAMES]).drop_duplicates("molecule")
    x = documentation_level(rec["rank_sid_pmid_10.0"].where(rec["hit_10.0"]).to_numpy())
    return pd.Series(tilt_weights(x, beta), index=rec["molecule"].to_numpy())


def training_frame(tables: dict, name: str, target=None, mol_weights: pd.Series | None = None) -> pd.DataFrame:
    """S1 + S2 training rows of split `name`; `mol_weights` (molecule -> weight) multiplies both."""
    parts = []
    for scenario, w in (("S1", MIX_S1), ("S2", 1 - MIX_S1)):
        t = subsample(tables[name, scenario])
        t = t[t.groupby("molecule_id")["hit"].transform("any")]
        weight = w * s2_doc_weights(t, target) if (target is not None and scenario == "S2") else w
        if mol_weights is not None:
            weight = weight * t["molecule_id"].map(mol_weights).fillna(1.0)
        parts.append(t.assign(group=scenario + "/" + t["molecule_id"], weight=weight))
    return pd.concat(parts, ignore_index=True).sort_values("group", kind="stable")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=None, help="fingerprint model whose tani scores to join")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--docweight", action="store_true",
                    help="weight S2 molecules to the class-2 documentation profile (data/interim/doc_target.npz)")
    ap.add_argument("--analogs", action="store_true", help="join results/analog_<split>_<scenario>.parquet")
    ap.add_argument("--danalogs", action="store_true", help="join results/danalog_<split>_<scenario>.parquet")
    ap.add_argument("--entropy", action="store_true", help="join results/entfeat_<split>_<scenario>.parquet")
    ap.add_argument("--calib-beta", type=float, default=None,
                    help="weight training molecules by casmi.calibration tilt weights with this beta")
    ap.add_argument("--drop", nargs="*", default=[], help="feature name prefixes to leave out (e.g. lsid lpmid pop)")
    ap.add_argument("--extra-train", nargs="*", default=[],
                    help="simulation splits whose results/trainframe_<model>_<split>.parquet rows join the deployment model")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="deployment models with these LightGBM seeds, saved as ranker_<tag>_all_s<seed>.txt")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    target = np.load(ROOT / "data" / "interim" / "doc_target.npz") if args.docweight else None
    mw = calibration_weights(args.calib_beta) if args.calib_beta is not None else None

    tables = {(n, s): load(n, s, args.model, args.analogs, args.entropy, args.danalogs) for n in NAMES for s in ("S1", "S2")}
    feats = [f for f in select_features(tables[NAMES[0], "S2"]) if not f.startswith(tuple(args.drop))]
    sizes = {n: len(Split.load(SPLITS / f"{n}.npz").truth) for n in NAMES}
    report = {"features": feats, "mix_s1": MIX_S1, "docweight": args.docweight, "drop": args.drop, "analogs": args.analogs, "danalogs": args.danalogs,
              "entropy": args.entropy,
              "calib_beta": args.calib_beta}
    for train, test in (NAMES, NAMES[::-1]):
        tr = training_frame(tables, train, target, mw)
        ds = lgb.Dataset(tr[feats], label=tr["hit"].astype(int), weight=tr["weight"],
                         group=tr.groupby("group", sort=False).size().to_numpy())
        booster = lgb.train(PARAMS, ds, num_boost_round=args.rounds)
        MODELS.mkdir(exist_ok=True)
        booster.save_model(str(MODELS / f"ranker_{args.tag}_{train}.txt"))
        res = {}
        for s in ("S1", "S2"):
            t = tables[test, s]
            score = booster.predict(t[feats])
            res[s] = mrr_from_ranks(expected_ranks(t["molecule_id"].to_numpy(), score, t["hit"].to_numpy()), sizes[test])
        res["mix"] = MIX_S1 * res["S1"] + (1 - MIX_S1) * res["S2"]
        imp = pd.Series(booster.feature_importance("gain"), index=feats).sort_values(ascending=False)
        res["importance"] = (imp / imp.sum()).round(3).to_dict()
        report[f"train_{train}_test_{test}"] = res
        log.info("train %s -> test %s: %s", train, test, {k: v for k, v in res.items() if k != "importance"})
    # Deployment model: both splits, same settings (no score: nothing is left out).
    tr = pd.concat([training_frame(tables, n, target, mw).assign(group=lambda d, n=n: n + "/" + d["group"]) for n in NAMES]
                   + [pd.read_parquet(frame_path(args.model, n, args.entropy, args.danalogs)).assign(group=lambda d, n=n: n + "/" + d["group"])
                      for n in args.extra_train])
    tr = tr.sort_values("group", kind="stable")
    ds = lgb.Dataset(tr[feats], label=tr["hit"].astype(int), weight=tr["weight"],
                     group=tr.groupby("group", sort=False).size().to_numpy())
    lgb.train(PARAMS, ds, num_boost_round=args.rounds).save_model(str(MODELS / f"ranker_{args.tag}_all.txt"))
    for sd in args.seeds or []:
        lgb.train({**PARAMS, "seed": sd}, ds, num_boost_round=args.rounds).save_model(
            str(MODELS / f"ranker_{args.tag}_all_s{sd}.txt"))
    (RESULTS / f"ranker_{args.tag}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
