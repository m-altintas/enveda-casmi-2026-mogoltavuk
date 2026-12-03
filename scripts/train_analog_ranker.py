"""Fit our analog lambdarank on build_analog_rows.py output and compare it with v66ag's analog_ranker3.txt.

FPNet features: only the fold-safe fold-0 logits exist for training queries (`fp_f0_*`); the A+B ensemble saw
them, so our model drops `fp_ab_*`. ranker3 is scored with fp_ab := fp_f0 (best available stand-in).
Metric per query group with the answer generated: reciprocal rank of the answer among the analogs
(5-fold out-of-fold, query-grouped), split by source (e180 / lib).

    python scripts/train_analog_ranker.py results/analog_rows.parquet results/analog_fp.npz models/analog_ranker_ours.txt
"""

import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
V66AG = ROOT / "ref/notebooks/dennis6886__v11/decoded/v66ag_files"
sys.path.insert(0, str(V66AG))
import analog_core as ac  # noqa: E402

FEATS = ac.FEATS + ["fp_f0_z", "fp_f0_rank"]
PARAMS = dict(objective="lambdarank", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambdarank_truncation_level=25,
              eval_at=[1, 5, 25], verbose=-1, seed=0)
N_ROUNDS = 300


def add_fp(rows: pd.DataFrame, fp_npz: str) -> pd.DataFrame:
    z = np.load(fp_npz)
    bits = np.load(ROOT / "data/external/fold_safe_fpnet/fp_bits.npy")
    logit = {k: v.astype(np.float32) for k, v in zip(z["keys"], z["f0"])}
    parts = []
    for qid, g in rows.groupby("qid", sort=False):
        zz = logit.get(qid)
        parts.append(ac.add_fp_features(g, zz, zz, bits))
    return pd.concat(parts)


def prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("qid", kind="stable").reset_index(drop=True)
    df["path_code"] = pd.Categorical(df.path_code.replace("nan", np.nan), categories=ac.PATH_CODES)
    return df


def rr(df: pd.DataFrame, score: np.ndarray) -> pd.Series:
    d = df[["qid", "label"]].assign(s=score)
    d["rank"] = d.groupby("qid").s.rank(ascending=False, method="first")
    return 1.0 / d[d.label == 1].groupby("qid")["rank"].min()


def summary(name: str, r: pd.Series, src: pd.Series) -> None:
    out = {s: (round(r[src.reindex(r.index) == s].mean(), 4), int((src.reindex(r.index) == s).sum()))
           for s in ("e180", "lib")}
    print(f"{name:<12} all {r.mean():.4f} (n {len(r)})  top1 {(r == 1).mean():.3f}  by source {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("fp")
    ap.add_argument("out")
    a = ap.parse_args()
    df = prep(add_fp(pd.read_parquet(a.rows), a.fp))
    df = df[df.groupby("qid").label.transform("max") > 0].reset_index(drop=True)
    src = df.groupby("qid").qid.first().str.split(":").str[0]
    print(f"{len(df):,} rows, {df.qid.nunique()} answered groups", flush=True)

    r3 = lgb.Booster(model_file=str(V66AG / "analog_ranker3.txt"))
    x3 = df.assign(fp_ab_z=df.fp_f0_z, fp_ab_rank=df.fp_f0_rank)[r3.feature_name()]
    summary("ranker3", rr(df, r3.predict(x3)), src)
    summary("max_sc", rr(df, df.max_sc.to_numpy()), src)

    oof = np.zeros(len(df))
    for tr, va in GroupKFold(5).split(df, groups=df.qid):
        d_tr = df.iloc[tr]
        ds = lgb.Dataset(d_tr[FEATS], d_tr.label, group=d_tr.groupby("qid", sort=False).size().to_numpy())
        oof[va] = lgb.train(PARAMS, ds, N_ROUNDS).predict(df.iloc[va][FEATS])
    summary("ours oof", rr(df, oof), src)

    ds = lgb.Dataset(df[FEATS], df.label, group=df.groupby("qid", sort=False).size().to_numpy())
    model = lgb.train(PARAMS, ds, N_ROUNDS)
    model.save_model(a.out)
    print("saved", a.out, "features", model.feature_name(), flush=True)


if __name__ == "__main__":
    main()
