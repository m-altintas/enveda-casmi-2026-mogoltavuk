"""Is AN2's absolute gate (top analog pred >= -0.5, then the best half) calibrated for our analog ranker?

AN2 (public e160 cell) inserts the top analog at rank 2 for molecules with direct < 0.80 whose top analog
pred clears -0.5, keeping the best half by pred. The gate was set on v66ag's ranker3 scale; pub531p feeds it
our ranker + ANALOG_PRED_SHIFT. Compares, per query group with direct < 0.80: the share clearing the gate,
the precision (top analog = answer) of the chosen half, and the shift that would match ranker3's share.
Our scores are out-of-fold for answered groups (GroupKFold as in train_analog_ranker.py).
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_analog_ranker import FEATS, N_ROUNDS, PARAMS, add_fp, prep  # noqa: E402

GATE, DIRECT_TAU, SHIFT = -0.5, 0.80, -1.0


def top1(df: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    d = df[["qid", "label", "direct"]].assign(pred=pred)
    i = d.groupby("qid").pred.idxmax()
    return d.loc[i].set_index("qid")


def gate_stats(t: pd.DataFrame, shift: float) -> dict:
    p = t.pred + shift
    elig = t[p >= GATE]
    chosen = elig.assign(p=p[p >= GATE]).sort_values("p", ascending=False).head(int(round(0.5 * len(elig))))
    return dict(share_eligible=len(elig) / len(t), n_chosen=len(chosen),
                precision_chosen=float((chosen.label > 0).mean()) if len(chosen) else float("nan"),
                precision_all=float((t.label > 0).mean()))


def main() -> None:
    df = pd.read_parquet(ROOT / "results/analog_rows.parquet")
    df = prep(add_fp(df, str(ROOT / "results/analog_fp.npz")))
    df = df[df.direct < DIRECT_TAU].reset_index(drop=True)
    answered = df.groupby("qid").label.transform("max") > 0
    print(f"{df.qid.nunique()} groups with direct < {DIRECT_TAU}, answered {df[answered].qid.nunique()}", flush=True)

    r3 = lgb.Booster(model_file=str(ROOT / "models/analog_ranker3_v66ag.txt"))
    p3 = r3.predict(df.assign(fp_ab_z=df.fp_f0_z, fp_ab_rank=df.fp_f0_rank)[r3.feature_name()])

    full = lgb.Booster(model_file=str(ROOT / "build/kaggle_analog_ranker/analog_ranker_mt.txt"))
    po = full.predict(df[full.feature_name()])          # unanswered groups: never in training
    a = df[answered]
    for k, (tr, va) in enumerate(GroupKFold(5).split(a, groups=a.qid)):
        d_tr = a.iloc[tr]
        ds = lgb.Dataset(d_tr[FEATS], d_tr.label, group=d_tr.groupby("qid", sort=False).size().to_numpy())
        m = lgb.train(PARAMS, ds, N_ROUNDS)
        po[a.index[va]] = m.predict(a.iloc[va][FEATS])
        print(f"fold {k} done", flush=True)

    t3, to = top1(df, p3), top1(df, po)
    rows = [dict(model="ranker3 (v66ag)", shift=0.0, **gate_stats(t3, 0.0)),
            dict(model="ours", shift=SHIFT, **gate_stats(to, SHIFT))]
    target = gate_stats(t3, 0.0)["share_eligible"]
    match = float(GATE - np.quantile(to.pred, 1 - target))
    rows.append(dict(model="ours, share-matched", shift=round(match, 3), **gate_stats(to, match)))
    print("top-1 pred quantiles 10/50/90: ranker3", np.round(np.quantile(t3.pred, [.1, .5, .9]), 3),
          "ours+shift", np.round(np.quantile(to.pred + SHIFT, [.1, .5, .9]), 3))
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    (ROOT / "results/an2_calibration.md").write_text(res.to_string(index=False))


if __name__ == "__main__":
    main()
