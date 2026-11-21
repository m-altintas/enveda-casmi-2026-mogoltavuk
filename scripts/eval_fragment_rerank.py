"""Rerank each molecule's top out-of-fold candidates with fragmentation scores; holdout CV.

Inputs: results/oof<tag>_<scenario>.parquet (cv_docweight.py --dump) and results/frag<tag>.parquet
(build_fragment_scores.py). Every variant is fitted on one holdout fold and evaluated on the
other (same crc32 folds as cv_docweight), so no molecule is scored by a model that saw it.

Variants: base (ranker alone), frag alone (diagnostic), linear (within-molecule z-scores,
base + w * frag, w picked on the other fold) and stage2 (LambdaRank on base and frag features).
Prints MRR per scenario, mix = 0.2 S1 + 0.8 S2, and paired bootstrap intervals against base.
"""

import argparse
import logging
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_candidate_fps import structure_ids  # noqa: E402
from cv_docweight import HOLD, fold_of, rr  # noqa: E402

from casmi.data import ROOT  # noqa: E402
from casmi.splits import Split  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
WEIGHTS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
STAGE2 = dict(objective="lambdarank", metric="map", eval_at=[25], learning_rate=0.05, num_leaves=15,
              min_data_in_leaf=50, feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, verbose=-1)


def zscore(t: pd.DataFrame, col: str) -> pd.Series:
    g = t.groupby("molecule_id")[col]
    return ((t[col] - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0.0)


def with_features(t: pd.DataFrame, frag_cols: list[str]) -> pd.DataFrame:
    t = t.assign(base_z=zscore(t, "score"),
                 base_rank=t.groupby("molecule_id")["score"].rank(ascending=False))
    for c in frag_cols:
        t[f"{c}_z"] = zscore(t, c)
        t[f"{c}_rank"] = t.groupby("molecule_id")[c].rank(ascending=False)
    return t


def stage2(train: pd.DataFrame, test: pd.DataFrame, feats: list[str]) -> np.ndarray:
    train = train[train.groupby("molecule_id")["hit"].transform("any")].sort_values("molecule_id", kind="stable")
    ds = lgb.Dataset(train[feats], label=train["hit"].astype(int),
                     group=train.groupby("molecule_id", sort=False).size().to_numpy())
    return lgb.train(STAGE2, ds, num_boost_round=200).predict(test[feats])


def evaluate(t: pd.DataFrame, ids: np.ndarray, folds: np.ndarray, frag: str) -> dict[str, pd.Series]:
    """Per-molecule reciprocal ranks for every variant, cross-fold."""
    out = {k: [] for k in ("base", "frag_alone", "linear", "stage2")}
    feats = ["score", "base_z", "base_rank", f"{frag}", f"{frag}_z", f"{frag}_rank"]
    fold_of_mol = pd.Series(folds, index=ids)
    t = t.assign(fold=t["molecule_id"].map(fold_of_mol))
    for k in (0, 1):
        test_ids, tr, te = ids[folds == k], t[t["fold"] != k], t[t["fold"] == k].reset_index(drop=True)
        out["base"].append(rr(te, te["score"].to_numpy(), test_ids))
        out["frag_alone"].append(rr(te, te[frag].fillna(-1).to_numpy() + 1e-6 * te["base_z"].to_numpy(), test_ids))
        tr_ids = ids[folds != k]
        best_w = max(WEIGHTS, key=lambda w: rr(tr, (tr["base_z"] + w * tr[f"{frag}_z"]).to_numpy(), tr_ids).mean())
        log.info("%s fold %d: linear w = %.2f", frag, k, best_w)
        out["linear"].append(rr(te, (te["base_z"] + best_w * te[f"{frag}_z"]).to_numpy(), test_ids))
        out["stage2"].append(rr(te, stage2(tr, te, feats), test_ids))
    return {k: pd.concat(v) for k, v in out.items()}


def bootstrap(d: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return tuple(np.percentile(means, [2.5, 97.5]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="_oof")
    ap.add_argument("--frag-tag", default="", help="suffix of the frag<tag><frag-tag>.parquet to evaluate")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    frag = pd.read_parquet(RESULTS / f"frag{args.tag}{args.frag_tag}.parquet")
    frag_cols = [c for c in frag.columns if c.startswith("frag")]
    ids = np.array(sorted(Split.load(ROOT / "data" / "splits" / f"{HOLD}.npz").truth))
    folds = fold_of(pd.Series(ids))
    res = {}
    for s in ("S1", "S2"):
        t = pd.read_parquet(RESULTS / f"oof{args.tag}_{s}.parquet")
        t = t.assign(sid=structure_ids(t).to_numpy().astype(str)).merge(frag, on=["molecule_id", "sid"], how="left")
        t = with_features(t.sort_values("molecule_id", kind="stable").reset_index(drop=True), frag_cols)
        for c in frag_cols:
            res[s, c] = evaluate(t, ids, folds, c)
    rows = []
    for c in frag_cols:
        for v in ("base", "frag_alone", "linear", "stage2"):
            s1, s2 = res["S1", c][v], res["S2", c][v]
            mix = 0.2 * s1.reindex(ids).fillna(0) + 0.8 * s2.reindex(ids).fillna(0)
            base_mix = 0.2 * res["S1", c]["base"].reindex(ids).fillna(0) + 0.8 * res["S2", c]["base"].reindex(ids).fillna(0)
            d = (mix - base_mix).to_numpy()
            lo, hi = bootstrap(d)
            rows.append(dict(feature=c, variant=v, S1=s1.mean(), S2=s2.mean(), mix=mix.mean(),
                             d_mix=d.mean(), lo=lo, hi=hi))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"frag_rerank{args.tag}{args.frag_tag}.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
