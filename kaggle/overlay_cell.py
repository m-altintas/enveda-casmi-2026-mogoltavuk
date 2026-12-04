# ===== MogolTavuk overlay: our spectrum models re-order same-formula groups of the final top 25 =====
# Scores: mfp dual-head embedding (fpdual_mfp_e4) + FPNet bank (fpnet_abo_full_s7/s8), summed within-group z.
# Group keeps its slots; key = z(1/(i+1)) + OURS_W * z(ours). Runs in a subprocess (our package is also named
# `casmi`, like the main engine's). Fail closed: any error or validation miss leaves submission.csv unchanged.
OURS_W = 0.5
OURS_LOCK1 = False
import json as _oj, os as _oo, subprocess as _osp, sys as _osys, time as _ot
from pathlib import Path as _OP
import pandas as _opd

_o_t0 = _ot.time()
_O = dict(w=OURS_W, lock1=OURS_LOCK1, status='not run')
try:
    # Our code and models ship as ONE tar named .pak (Kaggle unpacks .tar uploads) (dataset maltintas/casmi-mogoltavuk-overlay): loose files such as
    # pool_meta.parquet or fp_bits.npy would win the frozen core's shortest-path lookups. Unpacked outside /kaggle.
    _o_tar = sorted(_OP('/kaggle/input').rglob('ours_overlay.pak'), key=lambda p: len(str(p)))
    _o_code = []
    if _o_tar:
        import tarfile as _otf
        _o_code = [_OP('/tmp/ours_overlay_code')]
        if not (_o_code[0] / 'fpdual_mfp_e4.pt').exists():
            with _otf.open(_o_tar[0]) as _t:
                _t.extractall(_o_code[0], filter='data')
    _o_test = sorted([p for p in _OP('/kaggle/input').rglob('test.parquet')], key=lambda p: len(str(p)))
    _o_sub = _OP('/kaggle/working/submission.csv')
    if not (_o_code and _o_test and _o_sub.exists()):
        _O['status'] = f'inputs missing (code {len(_o_code)}, test {len(_o_test)}): submission unchanged'
    else:
        _o_dir = _OP('/kaggle/working/ours_overlay'); _o_dir.mkdir(exist_ok=True)
        (_o_dir / 'overlay.py').write_text(OURS_OVERLAY_SRC)
        (_o_dir / 'run.py').write_text(OURS_RUNNER_SRC)
        _o_env = dict(_oo.environ, PYTHONPATH=f"{_o_dir}:{_o_code[0] / 'src'}", PYTHONNOUSERSITE='1')
        _o_r = _osp.run([_osys.executable, str(_o_dir / 'run.py'), str(_o_code[0]), str(_o_test[0]), str(_o_sub),
                         str(_o_dir / 'submission_ours.csv'), str(OURS_W), str(int(OURS_LOCK1))],
                        cwd=str(_o_dir), env=_o_env, stdout=_osp.PIPE, stderr=_osp.STDOUT, text=True, timeout=3600)
        print(_o_r.stdout[-3000:], flush=True)
        if _o_r.returncode != 0:
            _O['status'] = f'runner exit {_o_r.returncode}: submission unchanged'
        else:
            _a = _opd.read_csv(_o_sub, dtype=str, keep_default_na=False)
            _b = _opd.read_csv(_o_dir / 'submission_ours.csv', dtype=str, keep_default_na=False)
            assert list(_a.molecule_id) == list(_b.molecule_id), 'molecule order'
            assert all(sorted(x.split(';')) == sorted(y.split(';')) for x, y in zip(_a.smiles, _b.smiles)), 'candidate sets'
            _a.to_csv(_o_dir / 'submission_before_ours.csv', index=False)
            _b.to_csv(_o_sub.with_suffix('.tmp'), index=False); _oo.replace(_o_sub.with_suffix('.tmp'), _o_sub)
            _O.update(_oj.load(open(_o_dir / 'audit.json')))
            _O['status'] = 'applied'
except Exception as _e:
    _O['status'] = f'failed ({type(_e).__name__}: {str(_e)[:200]}): submission unchanged'
_O['seconds'] = round(_ot.time() - _o_t0, 1)
print('[ours-overlay]', _oj.dumps(_O), flush=True)
