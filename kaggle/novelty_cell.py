# ===== NOVELTY GATE (own work, casmi.novelty): p(answer not among Engine 2's candidates) per test molecule =====
# Appended after the final submission cell. Code ships as one archive (.pak: Kaggle unpacks uploaded .tar files and
# loose files can win the stack's shortest-path globs); the pool comes from the v4g assets (casmi26-v2-pool, same
# bytes as our abo-v2-pool) and the stage-1 rows from maltintas/casmi-mogoltavuk-e2rows-all. Writes
# /kaggle/working/novelty.json. PROBE_Q > 0 blanks the lists of the PROBE_Q share of molecules with the highest
# p_absent (an LB probe of what those molecules contribute now); 0 leaves submission.csv untouched.
import glob as _ng, json as _nj, sys as _ns, tarfile as _nt, time as _ntime, types as _ntypes
from pathlib import Path as _NP

NOVELTY_ON = True
PROBE_Q = 0.0


def _novelty_find(pattern):
    hits = sorted(_ng.glob(f'/kaggle/input/**/{pattern}', recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return _NP(hits[0])


def _novelty_main():
    import pandas as pd
    t0 = _ntime.time()
    work = _NP('/kaggle/working/novelty_src')
    if not (work / 'src' / 'casmi_mt' / 'novelty.py').is_file():
        with _nt.open(_novelty_find('casmi-mogoltavuk-novelty/novelty.pak'), 'r:*') as tf:
            tf.extractall(work)
    _ns.path.insert(0, str(work / 'src'))
    _ns.modules.setdefault('pv_fp', _ntypes.SimpleNamespace(molecule_logits=lambda *a, **k: None))
    from casmi_mt import novelty  # unique name: the stack ships its own 'casmi' package
    comp = _novelty_find('test.parquet').parent
    structures = pd.read_parquet(work / 'structures.parquet').set_index('normalized_smiles')
    smi = pd.read_parquet(comp / 'train.parquet', columns=['normalized_smiles'])['normalized_smiles']
    row_keys = smi.map(structures['ik14c'].groupby(level=0).first()).to_numpy(dtype=object)
    out = _NP('/kaggle/working/novelty.json')
    feats = novelty.run(comp / 'test.parquet', comp / 'train.parquet', row_keys,
                        _novelty_find('casmi26-v2-pool/pool_meta.parquet').parent,
                        _novelty_find('casmi-mogoltavuk-e2rows-all/sim_rank_rows_nofp.npz'),
                        work / 'novelty_train.parquet', out, workers=4)
    print('[novelty]', len(feats), 'molecules, p_absent quantiles',
          feats['p_absent'].quantile([0.1, 0.5, 0.9]).round(3).to_dict(), f'{_ntime.time() - t0:.0f}s')
    if PROBE_Q > 0:
        sub = pd.read_csv('/kaggle/working/submission.csv', dtype=str, keep_default_na=False)
        p = sub['molecule_id'].map(_nj.loads(out.read_text())).fillna(0.0)
        k = int(round(PROBE_Q * len(sub)))
        blank = p.sort_values(ascending=False).index[:k]
        sub.loc[blank, 'smiles'] = 'C'
        sub.to_csv('/kaggle/working/submission.csv', index=False)
        print(f'[novelty] probe: blanked {k} lists, p_absent >= {p.loc[blank].min():.3f}')


if NOVELTY_ON:
    try:
        _novelty_main()
    except Exception:
        import traceback
        traceback.print_exc()
        print('[novelty] failed; submission.csv unchanged')
