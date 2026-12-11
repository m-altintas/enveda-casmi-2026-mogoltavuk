"""Add the GLPN arm to a 0.531-family kernel: GLACIER-PosNeg (all adducts, fold0 + fold1 mean) joins the e160
ranks 2-25 fusion on ICE-blind lists (neither ICEBERG nor GLACIER scored a member).

Weights follow the leak-free check (results/glpn_eval, neural4 + glpn 0.25: ICE-blind view +0.018 [+0.004, +0.036]):
the four neural lams x 0.75 plus GLPN 0.25. Lists where GLPN scores < 2 members keep the original four-scorer fusion.
Any GLPN failure leaves `_glpn_out` empty, so the cell falls back to its original behaviour.

    python scripts/build_glpn_arm.py build/kernel_pub532 build/kernel_pub532g pub532g
"""

import argparse
import base64
import json
import re
import zlib
from pathlib import Path

GLPN_DS = "maltintas/casmi-mogoltavuk-glpn"
BLOB_RE = re.compile(r"_E160_CELL35_Z = '([^']+)'")

ANCHOR_RUN = "            _audit['n_gl_scored'] = sum(1 for v in _gl_out.values() if isinstance(v, dict) and any(x is not None for x in v.values()))\n"
GLPN_RUN = """
        # ours (GLPN arm): GLACIER-PosNeg fold0 + fold1, all adducts, on ICE-blind lists only; fail-closed
        _glpn_out = {}
        _audit['glpn'] = {'status': 'off'}
        try:
            _gp_runner = next(iter(_ig_Path('/kaggle/input').rglob('glpn_runner.py')), None)
            _gp_blind = {m: c for m, c in _ice_cands_by_mid.items()
                         if not any(v is not None for v in (_ice_out.get(m) or {}).values())
                         and not any(v is not None for v in (_gl_out.get(m) or {}).values())}
            _audit['glpn'] = {'status': 'skipped', 'n_blind': len(_gp_blind), 'runner': _gp_runner is not None}
            _gp_left = (8.75 * 3600.0 - (_ig_time.time() - float(_nb_t0)) - 300.0) if isinstance(_nb_t0, (int, float)) else 3600.0
            if _gp_left < 2400.0:
                _audit['glpn']['status'] = f'skipped: {_gp_left:.0f}s left'
            elif _gp_runner is not None and _gp_blind and _ig_os.path.isfile(_ig_os.path.join(_root / 'ice_site', '.ice_site_ok')):
                _gp_stg = _root / 'glpn_pkg'
                _ig_shutil.rmtree(_gp_stg, ignore_errors=True); _gp_stg.mkdir(parents=True)
                for _e in _ig_Path(_gl_pkg).iterdir():
                    if _e.name not in ('gl_runner.py', '__pycache__'):
                        (_gp_stg / _e.name).symlink_to(_e, target_is_directory=_e.is_dir())
                (_gp_stg / 'gl_runner_base.py').symlink_to(_ig_Path(_gl_pkg) / 'gl_runner.py')
                _ig_shutil.copyfile(_gp_runner, _gp_stg / 'gl_runner.py')
                _gp_items = _ice_fuse.build_ice_input(_test_df, _gp_blind, covered_only=False)
                _gp_bgt = min(600.0, max(60.0, (_gp_left - 360.0) * 0.20)) if _is_rerun else 240.0
                _gp_runs = []
                for _f in (0, 1):
                    _ck = next(iter(_gp_runner.parent.rglob(f'glacier_posneg_fold{_f}.pt')), None)
                    if _ck is not None:
                        _gp_runs.append(_gl_fuse.run_gl(str(_gp_stg), _gp_items, workdir=str(_root / f'glpn_work{_f}'), device=_dev,
                                                        budget_s=_gp_bgt, site=str(_root / 'ice_site'), wheels=_ig_os.path.join(_ice_pkg, 'wheels'),
                                                        extra_args=['--ckpt', str(_ck), '--any-rdkit']))
                for _m in _gp_blind:
                    _d = {}
                    for _s in set().union(*[(r.get(_m) or {}).keys() for r in _gp_runs]) if _gp_runs else ():
                        _vs = [r[_m][_s] for r in _gp_runs if (r.get(_m) or {}).get(_s) is not None]
                        _d[_s] = (sum(_vs) / len(_vs)) if _vs else None
                    if sum(v is not None for v in _d.values()) >= 2:
                        _glpn_out[_m] = _d
                _ig_shutil.rmtree(_gp_stg, ignore_errors=True)
                _audit['glpn'].update(status='ran', n_runs=len(_gp_runs), n_scored=len(_glpn_out), budget_s=round(_gp_bgt))
        except Exception as _gp_e:
            _glpn_out = {}
            _audit['glpn'] = {'status': f'error: {repr(_gp_e)[:300]}'}
"""

ANCHOR_FUSE = "                _sdicts, _lams = [_v10d, _v9d, _cd, _v11d], [0.48, 0.22, 0.16, 0.14]; _audit['n_neg_fused'] += 1\n"
GLPN_FUSE = """                _gpd = _glpn_out.get(_mid)
                if _gpd:
                    _sdicts, _lams = [_v10d, _v9d, _cd, _v11d, _gpd], [0.36, 0.165, 0.12, 0.105, 0.25]
                    _audit['glpn']['n_fused'] = _audit['glpn'].get('n_fused', 0) + 1
"""


def patch_source(src: str) -> str:
    for anchor in (ANCHOR_RUN, ANCHOR_FUSE):
        if src.count(anchor) != 1:
            raise ValueError(f"anchor not unique: {anchor[:80]!r}")
    src = src.replace(ANCHOR_RUN, ANCHOR_RUN + GLPN_RUN)
    return src.replace(ANCHOR_FUSE, ANCHOR_FUSE + GLPN_FUSE)


def patch_cell(cell_src: str) -> str:
    m = BLOB_RE.search(cell_src)
    if m is None:
        raise ValueError("e160 blob not found")
    src = zlib.decompress(base64.b64decode(m.group(1))).decode("utf-8")
    new = patch_source(src)
    compile(new, "e160_glpn.py", "exec")
    blob = base64.b64encode(zlib.compress(new.encode("utf-8"), 9)).decode("ascii")
    return cell_src[:m.start(1)] + blob + cell_src[m.end(1):]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src_dir", type=Path)
    ap.add_argument("dst_dir", type=Path)
    ap.add_argument("name")
    a = ap.parse_args()
    meta = json.loads((a.src_dir / "kernel-metadata.json").read_text())
    nb = json.loads((a.src_dir / meta["code_file"]).read_text())
    hits = [c for c in nb["cells"] if c["cell_type"] == "code" and "_E160_CELL35_Z" in "".join(c["source"])]
    if len(hits) != 1:
        raise ValueError(f"expected one e160 cell, found {len(hits)}")
    hits[0]["source"] = patch_cell("".join(hits[0]["source"]))
    a.dst_dir.mkdir(parents=True, exist_ok=True)
    meta.update(id=f"maltintas/casmi-mogoltavuk-{a.name}", title=f"casmi-mogoltavuk-{a.name}", code_file=f"{a.name}.ipynb")
    if GLPN_DS not in meta["dataset_sources"]:
        meta["dataset_sources"].append(GLPN_DS)
    (a.dst_dir / meta["code_file"]).write_text(json.dumps(nb, indent=1))
    (a.dst_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(a.name, "ok")


if __name__ == "__main__":
    main()
