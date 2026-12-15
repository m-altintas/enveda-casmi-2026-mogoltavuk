"""Metrics, fusions, bootstrap CIs and agreement table for scripts/eval_glpn_vs_neural.py."""

import math
from pathlib import Path

import numpy as np
import pandas as pd

NEURAL = ("v10", "v9", "cp", "v11")
N4 = dict(v10=0.48, v9=0.22, cp=0.16, v11=0.14)
P6_NO_ICE = dict(gl=0.25, v10=0.22, v9=0.10, cp=0.10, v11=0.08)       # e160 6P lams minus ICE (renormalised below)
K5_GL = dict(gl=0.34, v10=0.26, v9=0.14, cp=0.14, v11=0.12)           # e160 5P branch used when only GL is present
GLPN_W = (0.15, 0.25, 0.35)
N_BOOT, BOOT_SEED = 2000, 0


def _zscore_dict(smis, d):  # verbatim e160
    arr = np.array([float(d[s]) if (d and s in d and d[s] is not None and math.isfinite(d[s])) else np.nan for s in smis], dtype=np.float64)
    ok = np.isfinite(arr)
    if ok.sum() < 2:
        return np.zeros(len(smis), dtype=np.float64)
    sd = float(np.std(arr[ok]))
    if sd < 1e-9:
        return np.zeros(len(smis), dtype=np.float64)
    return np.where(ok, (arr - float(np.mean(arr[ok]))) / sd, 0.0)


def _norm(w):
    s = sum(w.values())
    return {k: v / s for k, v in w.items()}


def fusions():
    f = {"neural4": N4}
    for w in GLPN_W:
        f[f"neural4+glpn{w:.2f}"] = {**{k: v * (1 - w) for k, v in N4.items()}, "glpn": w}
    f["6P_noICE(gl)"] = _norm(P6_NO_ICE)
    f["6P_noICE(glpn)"] = _norm({("glpn" if k == "gl" else k): v for k, v in P6_NO_ICE.items()})
    f["5P_gl(gl)"] = K5_GL
    f["5P_gl(glpn)"] = {("glpn" if k == "gl" else k): v for k, v in K5_GL.items()}
    return f


def _rank(scores, true_i):
    """Pessimistic rank of the true candidate (ties count against it; NaN = worst). NaN if the true is unscored."""
    t = scores[true_i]
    if not np.isfinite(t):
        return np.nan
    other = np.delete(scores, true_i)
    return 1 + int(np.sum(np.nan_to_num(other, nan=-np.inf) >= t))


def load_scores(out: Path, smoke: bool) -> pd.DataFrame:
    sfx = "_smoke" if smoke else ""
    c = pd.read_parquet(out / "cands.parquet")
    q = pd.read_parquet(out / "queries.parquet")
    parts = [pd.read_parquet(p) for p in (out / f"scores_neural{sfx}.parquet", out / f"scores_gl{sfx}.parquet") if p.exists()]
    sims = out / f"glpn_spec_sims{sfx}.parquet"
    if sims.exists():
        import eval_glpn_vs_neural as ev
        s = pd.read_parquet(sims).merge(q[["spec_id", "ionization_mode", "adduct"]], on="spec_id")
        for view in ev.VIEWS:
            vs = s[s.spec_id.isin(ev.view_rows(q, view).spec_id)]
            g = vs.groupby(["molecule_id", "smiles"]).sim.mean().reset_index(name="score")   # nanmean over spectra
            parts.append(g.assign(view=view, scorer="glpn"))
    long = pd.concat(parts, ignore_index=True)
    wide = long.pivot_table(index=["molecule_id", "smiles", "view"], columns="scorer", values="score", aggfunc="first",
                            dropna=False).reset_index()
    rows = []
    for view in ("full", "neg", "nomh"):
        rows.append(c.assign(view=view).merge(wide[wide.view == view], on=["molecule_id", "smiles", "view"], how="left"))
    df = pd.concat(rows, ignore_index=True)
    df.loc[df.view != "full", "v7g"] = np.nan        # retrieval score used every spectrum: valid in the full view only
    return df


def classify(q: pd.DataFrame) -> pd.Series:
    def one(g):
        pos = g[g.ionization_mode == "positive"]
        if pos.empty:
            return "neg_only"
        return "pos_MH" if (pos.adduct == "[M+H]+").any() else "pos_noMH"
    return q.groupby("molecule_id").apply(one)


def per_molecule(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (view, molecule): reciprocal ranks and top-1 picks for every scorer and fusion."""
    fus = fusions()
    scorers = [s for s in ("v10", "v9", "cp", "v11", "gl", "glpn", "v7g") if s in df.columns]
    out = []
    for (view, mid), g in df.groupby(["view", "molecule_id"], sort=False):
        g = g.sort_values("pos")
        smis = list(g.smiles); ti = int(np.flatnonzero(g.is_true.to_numpy())[0])
        d = {s: dict(zip(smis, g[s])) for s in scorers}
        has = {s: any(v is not None and np.isfinite(v) for v in d[s].values()) for s in scorers}
        if len(smis) < 2 or not any(has.get(s) for s in NEURAL + ("glpn", "gl")):
            continue
        row = dict(view=view, molecule_id=mid, n_cands=len(smis), fold=int(g.fold.iloc[0]))
        for s in scorers:
            arr = np.array([np.nan if v is None else float(v) for v in d[s].values()])
            r = _rank(arr, ti)
            row[f"rr_{s}"] = 1.0 / r if np.isfinite(r) else np.nan
            row[f"top1_{s}"] = smis[int(np.nanargmax(arr))] if np.isfinite(arr).any() else None
        for name, w in fus.items():
            if not all(k in d for k in w):
                continue
            z = sum(lam * _zscore_dict(smis, d[k]) for k, lam in w.items())
            row[f"rr_{name}"] = 1.0 / _rank(z, ti)
            row[f"top1_{name}"] = smis[int(np.argmax(z))] if np.ptp(z) > 0 else None
        row["true_smiles"] = smis[ti]
        row["rr_random"] = sum(1.0 / k for k in range(1, len(smis) + 1)) / len(smis)
        out.append(row)
    return pd.DataFrame(out)


def boot_ci(a, b, rng):
    """Paired bootstrap (molecule resampling) of mean(a - b); NaN pairs dropped."""
    m = np.isfinite(a) & np.isfinite(b)
    d = (a - b)[m]
    if len(d) < 2:
        return float("nan"), float("nan"), float("nan"), len(d)
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    bs = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(d)


def report(out: Path, smoke: bool = False) -> None:
    q = pd.read_parquet(out / "queries.parquet")
    cls = classify(q)
    df = load_scores(out, smoke)
    pm = per_molecule(df)
    pm["cls"] = pm.molecule_id.map(cls)
    pm.to_parquet(out / f"per_molecule{'_smoke' if smoke else ''}.parquet", index=False)
    df.to_parquet(out / f"candidate_scores{'_smoke' if smoke else ''}.parquet", index=False)

    groups = {"all (full)": (pm.view == "full"),
              "neg_only (full)": (pm.view == "full") & (pm.cls == "neg_only"),
              "pos_MH (full)": (pm.view == "full") & (pm.cls == "pos_MH"),
              "pos_noMH (full)": (pm.view == "full") & (pm.cls == "pos_noMH"),
              "sim-neg view": pm.view == "neg",
              "sim-ICE-blind view (no [M+H]+)": pm.view == "nomh"}
    keys = [c[3:] for c in pm.columns if c.startswith("rr_")]
    lines = ["# GLPN vs neural isomer scorers (leak-free, TimNP-CV-500 folds 0/1)", ""]
    n_c = df[df.view == "full"].groupby("molecule_id").size()
    lines += [f"Molecules: {pm[pm.view=='full'].shape[0]} (classes: {pm[pm.view=='full'].cls.value_counts().to_dict()}); "
              f"candidates/list median {int(n_c.median())}, min {int(n_c.min())}; lists < 2 dropped. `random` = expected MRR of a random order for the actual list sizes.", "",
              "## MRR / top-1 (rows: scorer or fusion; n = molecules where the true candidate has a score)", ""]
    hdr = "| scorer | " + " | ".join(groups) + " |"
    lines += [hdr, "|" + "---|" * (len(groups) + 1)]
    for k in keys:
        cells = []
        for gm in groups.values():
            v = pm.loc[gm, f"rr_{k}"]
            v = v[np.isfinite(v)]
            t1 = "" if k == "random" else f" / {(v == 1).mean():.2f}"
            cells.append(f"{v.mean():.3f}{t1} (n{len(v)})" if len(v) else "-")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")

    rng = np.random.default_rng(0)
    lines += ["", "## Paired bootstrap deltas (MRR, 95% CI, 2000 reps, molecule resampling)", "",
              "| comparison | group | delta | CI | n |", "|---|---|---|---|---|"]
    comps = [(f"neural4+glpn{w:.2f}", "neural4") for w in GLPN_W] + [("6P_noICE(glpn)", "6P_noICE(gl)"),
                                                                     ("5P_gl(glpn)", "5P_gl(gl)"), ("glpn", "gl")]
    for a_, b_ in comps:
        for gname in groups:
            if a_.startswith(("6P", "5P", "glpn")) and a_ != "glpn" and "neg" in gname:
                continue
            gm = groups[gname]
            if f"rr_{a_}" not in pm or f"rr_{b_}" not in pm:
                continue
            d, lo, hi, n = boot_ci(pm.loc[gm, f"rr_{a_}"].to_numpy(float), pm.loc[gm, f"rr_{b_}"].to_numpy(float), rng)
            if n:
                lines.append(f"| {a_} - {b_} | {gname} | {d:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {n} |")

    lines += ["", "## GLPN top-1 agreement with neural4 top-1 (veto / confirmation signal)", "",
              "| group | n4 right: GLPN agrees | n4 wrong: GLPN agrees | P(n4 right given agree) | P(n4 right given disagree) | GLPN right when n4 wrong |",
              "|---|---|---|---|---|---|"]
    for gname, gm in groups.items():
        s = pm[gm & pm.top1_glpn.notna() & pm.top1_neural4.notna()]
        if s.empty:
            continue
        right = s.top1_neural4 == s.true_smiles
        agree = s.top1_glpn == s.top1_neural4
        glpn_r = s.top1_glpn == s.true_smiles
        f = lambda x, y: f"{int((x & y).sum())}/{int(y.sum())}"  # noqa: E731
        lines.append(f"| {gname} | {f(agree, right)} | {f(agree, ~right)} | {f(right, agree)} | {f(right, ~agree)} | {f(glpn_r, ~right)} |")
    txt = "\n".join(lines) + "\n"
    (out / f"summary{'_smoke' if smoke else ''}.md").write_text(txt)
    print(txt)
