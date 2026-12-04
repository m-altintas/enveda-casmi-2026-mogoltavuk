"""Build a kernel arm whose ICE/GL cell orders the leader's formula group with the learned ranker (D3).

Takes a built kernel dir (notebook + kernel-metadata.json) whose last code cell is the guarded ICE/GL fusion v2,
replaces the cell's `rerank_multi` call with: rerank_multi for every group, then the leader's formula group
re-sorted by the learned ranker (casmi.stage2_fm features, LightGBM booster) in the same slots. Any failure in the
learned step keeps the fixed-fusion order. Attaches the dataset that ships stage2_fm.py + the booster.

    python scripts/build_stage2_kernel.py build/kernel_pub517p4 build/kernel_pub517p5 casmi-mogoltavuk-pub517p5
"""

import argparse
import copy
import json
from pathlib import Path

DATASET = "maltintas/casmi-mogoltavuk-stage2"
OLD = """                _order = _gl_fuse.rerank_multi(_top25, None, _base_scores, _fms,
                                               [_ice_m if isinstance(_ice_m, dict) else {}, _gl_m if isinstance(_gl_m, dict) else {}],
                                               [0.5, 0.5], top_n=25, min_covered=2)
"""
NEW = """                _order = _gl_fuse.rerank_multi(_top25, None, _base_scores, _fms,
                                               [_ice_m if isinstance(_ice_m, dict) else {}, _gl_m if isinstance(_gl_m, dict) else {}],
                                               [0.5, 0.5], top_n=25, min_covered=2)
                _order = _s2_leader(_top25, _fms, _ice_m, _gl_m, _order)
"""
SETUP = '''
# ===== D3 learned leader-group ranker (MogolTavuk, own work) =====
import json
from pathlib import Path
_S2 = dict(status='not loaded', groups=0, changed=0, leader_moves=0, errors=0)
try:
    import lightgbm as _s2_lgb, sys as _s2_sys
    _s2_hits = sorted(Path('/kaggle/input').rglob('stage2_fm_mt.txt'), key=lambda p: len(str(p)))
    _s2_sys.path.insert(0, str(_s2_hits[0].parent))
    import stage2_fm as _s2_fm
    _S2_BOOST = _s2_lgb.Booster(model_file=str(_s2_hits[0]))
    _S2['status'] = 'loaded'
except Exception as _e:
    _S2_BOOST, _S2['status'] = None, f'load failed ({type(_e).__name__}: {_e})'


def _s2_leader(top, fms, ice_m, gl_m, order):
    """Re-sort the leader's formula group (slots kept) by the learned ranker; fixed-fusion order on any failure."""
    if _S2_BOOST is None:
        return order
    try:
        idx = [i for i, f in enumerate(fms[:25]) if f and f == fms[0]]
        ice_m = ice_m if isinstance(ice_m, dict) else {}
        gl_m = gl_m if isinstance(gl_m, dict) else {}
        sc = {'ice': [ice_m.get(top[i]) for i in idx], 'gl': [gl_m.get(top[i]) for i in idx]}
        n_cov = max(sum(_s2_fm._clean(v) == _s2_fm._clean(v) for v in sc[m]) for m in sc)
        if len(idx) < 2 or n_cov < 2:
            return order
        val = _S2_BOOST.predict(_s2_fm.group_features([i + 1 for i in idx], sc))
        new = [idx[k] for k in sorted(range(len(idx)), key=lambda k: (-val[k], k))]
        out = list(order)
        for slot, src in zip(idx, new):
            out[slot] = src
        _S2['groups'] += 1
        _S2['changed'] += int([out[i] for i in idx] != [order[i] for i in idx])
        _S2['leader_moves'] += int(out[0] != order[0])
        return out
    except Exception:
        _S2['errors'] += 1
        return order
'''
REPORT = "            print('[stage2]', json.dumps(_S2), flush=True)\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("slug")
    a = ap.parse_args()
    meta = json.loads((a.src / "kernel-metadata.json").read_text())
    nb = json.loads((a.src / meta["code_file"]).read_text())
    cell = [c for c in nb["cells"] if c["cell_type"] == "code"][-1]
    src = "".join(cell["source"])
    assert src.count(OLD) == 1, "rerank_multi call not found exactly once"
    anchor = "            _new_df = _sub_orig.copy()\n"
    assert src.count(anchor) == 1, "report anchor not found"
    src = SETUP + src.replace(OLD, NEW).replace(anchor, REPORT + anchor)
    cell["source"] = src.splitlines(keepends=True)
    a.dst.mkdir(parents=True, exist_ok=True)
    code_file = f"{a.slug.split('-')[-1]}.ipynb"
    (a.dst / code_file).write_text(json.dumps(nb, indent=1))
    meta = copy.deepcopy(meta)
    meta.update(id=f"maltintas/{a.slug}", title=a.slug, code_file=code_file)
    meta.pop("id_no", None)
    if DATASET not in meta["dataset_sources"]:
        meta["dataset_sources"].append(DATASET)
    (a.dst / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {a.dst / code_file}")


if __name__ == "__main__":
    main()
