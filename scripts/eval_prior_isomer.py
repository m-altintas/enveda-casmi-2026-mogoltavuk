"""Does a popularity prior (PubChem substances / PubMed) rank the true isomer above hard same-formula decoys?

Uses the leak-free candidate lists from results/glpn_eval (CV500 x identity folds 0/1, jnliang hard decoys)
and the PubChem tier arrays (ln(1+substances), ln(1+PubMed)). Control: decoys restricted to train structures
(pool src 1/3), so true and decoys are equally likely to carry public spectra.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NEURAL = {'v10': 0.48, 'v9': 0.22, 'cp': 0.16, 'v11': 0.14}


def load_prior(keys, prior_dir):
    """Max ln(1+substances) / ln(1+PubMed) per ik14 over the tier and its two supplements."""
    want = np.array(sorted(keys), dtype='S14')
    out = {}
    for pre in ('', 'delta_', 'growth_'):
        ik_p = (prior_dir / f'{pre}pc_ik14.npy')
        ik = np.load(ik_p, mmap_mode='r')
        lsid = np.load(prior_dir / f'{pre}pc_lsid.npy', mmap_mode='r')
        lpmid = np.load(prior_dir / f'{pre}pc_lpmid.npy', mmap_mode='r')
        step = 10_000_000
        for i in range(0, len(ik), step):
            blk = np.asarray(ik[i:i + step])
            hit = np.nonzero(np.isin(blk, want))[0]
            for j in hit:
                k = blk[j].decode()
                s, p = float(lsid[i + j]), float(lpmid[i + j])
                o = out.get(k, (0.0, 0.0))
                out[k] = (max(o[0], s), max(o[1], p))
    return out


def z(a):
    a = np.asarray(a, dtype=float)
    ok = np.isfinite(a)
    if ok.sum() < 2 or np.nanstd(a) < 1e-9:
        return np.where(ok, 0.0, np.nan)
    return (a - np.nanmean(a)) / np.nanstd(a)


def rr(scores, is_true):
    s = np.nan_to_num(np.asarray(scores, float), nan=-1e9)
    t = s[is_true][0]
    return 1.0 / (1 + int((s[~is_true] >= t).sum()))


def evaluate(df, w_prior, prior_col):
    rows = []
    for mid, g in df.groupby('molecule_id', sort=False):
        t = g.is_true.values
        if t.sum() != 1 or len(g) < 2:
            continue
        neu = sum(w * np.nan_to_num(z(g[c].values)) for c, w in NEURAL.items())
        pri = np.nan_to_num(z(g[prior_col].values))
        rows.append(dict(molecule_id=mid, n=len(g),
                         neural=rr(neu, t), prior=rr(g[prior_col].values, t),
                         fused=rr(neu + w_prior * pri, t)))
    return pd.DataFrame(rows)


def boot(d, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (reps, len(d)))
    m = d[idx].mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cands', default=ROOT / 'results/glpn_eval/candidate_scores.parquet')
    ap.add_argument('--pool', default=ROOT / 'data/external/abo-v2-pool/pool_meta.parquet')
    ap.add_argument('--prior', default=ROOT / 'data/external/pubchem_prior')
    ap.add_argument('--out', default=ROOT / 'results/prior_eval')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    c = pd.read_parquet(a.cands)
    c = c[c.view == 'full'].copy()
    pr = load_prior(set(c.key.dropna()), Path(a.prior))
    c['lsid'] = c.key.map(lambda k: pr.get(k, (0.0, 0.0))[0])
    c['lpmid'] = c.key.map(lambda k: pr.get(k, (0.0, 0.0))[1])
    c['in_pc'] = c.key.map(lambda k: k in pr)
    src = pd.read_parquet(a.pool, columns=['key', 'src']).drop_duplicates('key').set_index('key').src
    c['src'] = c.key.map(src).fillna(0).astype(int)
    c.to_parquet(out / 'candidates_with_prior.parquet')

    lines = [f'# Popularity prior on leak-free isomer lists ({c.molecule_id.nunique()} molecules)', '',
             f'True candidates found in PubChem tier: {c[c.is_true].in_pc.mean():.2f}; decoys: {c[~c.is_true].in_pc.mean():.2f}',
             f'Mean lsid true {c[c.is_true].lsid.mean():.2f} vs decoys {c[~c.is_true].lsid.mean():.2f}', '']
    ctrl = c[c.is_true | c.src.isin([1, 3])]
    for name, df in (('all decoys', c), ('control: train-structure decoys only', ctrl)):
        lines += [f'## {name}', '', '| prior | w | neural4 | prior alone | fused | delta [95% CI] | delta on neural-wrong |',
                  '|---|---|---|---|---|---|---|']
        for col in ('lsid', 'lpmid'):
            for w in (0.1, 0.2, 0.35, 0.5):
                r = evaluate(df, w, col)
                d = (r.fused - r.neural).values
                m, lo, hi = boot(d)
                wrong = r.neural < 1
                lines.append(f'| {col} | {w} | {r.neural.mean():.3f} | {r.prior.mean():.3f} | {r.fused.mean():.3f} | '
                             f'{m:+.3f} [{lo:+.3f}, {hi:+.3f}] | {(r.fused - r.neural)[wrong].mean():+.3f} (n={wrong.sum()}) |')
        lines.append('')
    (out / 'summary.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
