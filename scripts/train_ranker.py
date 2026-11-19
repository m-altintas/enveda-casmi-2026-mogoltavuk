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
from casmi.fusion import expected_ranks, mrr_from_ranks
from casmi.ranker import FEATURES, add_features, subsample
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


def load(name: str, scenario: str, model: str | None) -> pd.DataFrame:
    t = pd.read_parquet(RESULTS / f"table_{name}_{scenario}.parquet")
    if model:
        fp = pd.read_parquet(RESULTS / f"cands_{model}_{name}.parquet", columns=["molecule", "ik14", "tani"])
        t = t.drop(columns="tani", errors="ignore").merge(
            fp.rename(columns={"molecule": "molecule_id"}), on=["molecule_id", "ik14"], how="left"
        )
    t = t.sort_values("molecule_id", kind="stable").reset_index(drop=True)
    return add_features(t)


def training_frame(tables: dict, name: str) -> pd.DataFrame:
    parts = []
    for scenario, w in (("S1", MIX_S1), ("S2", 1 - MIX_S1)):
        t = subsample(tables[name, scenario])
        t = t[t.groupby("molecule_id")["hit"].transform("any")]
        parts.append(t.assign(group=scenario + "/" + t["molecule_id"], weight=w))
    return pd.concat(parts, ignore_index=True).sort_values("group", kind="stable")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=None, help="fingerprint model whose tani scores to join")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--rounds", type=int, default=300)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    feats = [f for f in FEATURES if args.model or not f.startswith("tani")]

    tables = {(n, s): load(n, s, args.model) for n in NAMES for s in ("S1", "S2")}
    sizes = {n: len(Split.load(SPLITS / f"{n}.npz").truth) for n in NAMES}
    report = {"features": feats, "mix_s1": MIX_S1}
    for train, test in (NAMES, NAMES[::-1]):
        tr = training_frame(tables, train)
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
    tr = pd.concat([training_frame(tables, n).assign(group=lambda d, n=n: n + "/" + d["group"]) for n in NAMES])
    tr = tr.sort_values("group", kind="stable")
    ds = lgb.Dataset(tr[feats], label=tr["hit"].astype(int), weight=tr["weight"],
                     group=tr.groupby("group", sort=False).size().to_numpy())
    lgb.train(PARAMS, ds, num_boost_round=args.rounds).save_model(str(MODELS / f"ranker_{args.tag}_all.txt"))
    (RESULTS / f"ranker_{args.tag}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
