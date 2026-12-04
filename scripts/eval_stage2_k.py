"""Learned isomer-group ranker on kernel-parity ICE/GL scores (D3), against the frozen cell's fixed fusion.

Groups: results/s2clusters.parquet (the stage-1 leader's isomer cluster in the top 25, positions = stage-1 list
positions). Scores: results/{iceberg,glacier}_k__s2_<split>.parquet (scripts/fm_kernel_score.py). Features and the
baseline come from casmi.stage2_fm, the same code the Kaggle cell runs. Slots are kept; only the group's order
changes. Reports MRR@25 change vs the stage-1 order for the fixed fusion and the learned ranker, and the paired
difference learned - fixed, per scenario, for several train -> test directions.

    python scripts/eval_stage2_k.py [--save models/stage2_fm.txt]
"""

import argparse
import logging

import numpy as np
import pandas as pd

from casmi.data import ROOT
from casmi.stage2_fm import FEATURES, FM_NAMES, fixed_fusion, group_features

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
MODELS = {"ice": "iceberg", "gl": "glacier"}


def load() -> pd.DataFrame:
    cl = pd.read_parquet(RESULTS / "s2clusters.parquet").sort_values(["group", "rank1"], kind="stable")
    for short, model in MODELS.items():
        parts = [pd.read_parquet(p).assign(split=p.stem.split("__s2_")[1])
                 for p in RESULTS.glob(f"{model}_k__s2_*.parquet")]
        sc = pd.concat(parts).rename(columns={"molecule_id": "mol", "ex_mean": short})
        cl = cl.merge(sc[["split", "mol", "sid", short]], on=["split", "mol", "sid"], how="left")
    return cl


def groups(cl: pd.DataFrame) -> list[dict]:
    """Per multi-member group with a scored split: features, fixed-fusion value, labels, slots."""
    out = []
    for g, sub in cl.groupby("group", sort=False):
        if len(sub) < 2 or sub[list(FM_NAMES)].isna().all().all():
            continue
        pos = sub["rank1"].astype(int).tolist()
        sc = {m: sub[m].tolist() for m in FM_NAMES}
        out.append(dict(group=g, split=sub["split"].iat[0], S=int(sub["S"].iat[0]), pos=pos, y=sub["y"].to_numpy(),
                        X=group_features(pos, sc), fixed=fixed_fusion(pos, sc)))
    return out


def rr(pos: list[int], y: np.ndarray, value: np.ndarray) -> float:
    order = sorted(range(len(pos)), key=lambda k: (-value[k], k))
    hit = [i for i, k in enumerate(order) if y[k]]
    return 1.0 / pos[hit[0]] if hit and pos[hit[0]] <= 25 else 0.0


def fit(gs: list[dict]):
    import lightgbm as lgb

    gs = [g for g in gs if g["y"].any()]
    rk = lgb.LGBMRanker(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8,
                        subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    rk.fit(np.vstack([g["X"] for g in gs]), np.concatenate([g["y"] for g in gs]).astype(int),
           group=[len(g["y"]) for g in gs])
    log.info("fitted on %d groups", len(gs))
    return rk


def ci(d: np.ndarray, n: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def report(rk, gs: list[dict], label: str) -> None:
    gs = [g for g in gs if g["y"].any()]
    for s in (0, 1):
        part = [g for g in gs if g["S"] == s]
        if not part:
            continue
        r0 = np.array([rr(g["pos"], g["y"], -np.asarray(g["pos"], float)) for g in part])
        rf = np.array([rr(g["pos"], g["y"], g["fixed"]) for g in part])
        learned = [rk.predict(g["X"]) for g in part]
        rl = np.array([rr(g["pos"], g["y"], v) for g, v in zip(part, learned)])
        lock = [np.where(np.arange(len(v)) == 0, np.inf, v) for v in learned]
        rk1 = np.array([rr(g["pos"], g["y"], v) for g, v in zip(part, lock)])
        lo, hi = ci(rl - rf)
        log.info("%-14s S%d n %4d: base %.4f fixed %+.4f learned %+.4f lock1 %+.4f | learned-fixed %+.4f "
                 "[%+.4f, %+.4f]", label, s + 1, len(part), r0.mean(), (rf - r0).mean(), (rl - r0).mean(),
                 (rk1 - r0).mean(), (rl - rf).mean(), lo, hi)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", default="", help="fit on all scored groups and save the booster here")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    gs = groups(load())
    by = {k: [g for g in gs if f(g["split"])] for k, f in {
        "np": lambda s: s == "np_examples", "lib6": lambda s: s.startswith("lib_"),
        "A": lambda s: s.startswith(("holdout", "sim"))}.items()}
    log.info("scored groups: %s", {k: len(v) for k, v in by.items()})
    if by["lib6"]:
        report(fit(by["lib6"]), by["np"], "lib6->np")
    if by["A"]:
        report(fit(by["A"]), by["np"], "A->np")
        report(fit(by["A"] + by["lib6"]), by["np"], "A+lib6->np")
        report(fit(by["A"]), by["lib6"], "A->lib6")
        report(fit(by["lib6"]), by["A"], "lib6->A")
    if a.save:
        rk = fit(by["A"] + by["lib6"] + by["np"])
        rk.booster_.save_model(str(ROOT / a.save))
        log.info("saved %s (%d features: %s)", a.save, len(FEATURES), FEATURES)


if __name__ == "__main__":
    main()
