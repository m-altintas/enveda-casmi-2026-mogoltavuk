"""C2P arm: popularity-backed rank-1 swap. A same-formula challenger in the final top K takes rank 1 when PubMed
knows it far better than the leader and the four e160 neural scorers barely prefer the leader.

Evidence (leak-free TimNP-CV-500 isomer lists, results/prior_eval, 207 lists): with D = 2 (ln(1+PubMed) at least 2
higher, about 7x the papers) and M = 1 (fused neural z gap leader - challenger at most 1), 36 swaps, 30 fix rank 1,
0 break it; with train-structure decoys only (decoys equally likely to carry spectra), 11 swaps, 7 fix, 0 break.
The pipeline uses popularity only on ranks 2-25 (DocPrior) and inside Engine 1, so rank 1 is open to it.

One new cell after the neon17 cell (before the final proof cell), fail-closed, dry run in the commit.
Scope 'blind' = ICE-blind lists only (as c2a); 'all' = every list below the library guard.

    python scripts/build_prior_arm.py build/kernel_pub532g build/kernel_pub532gpa pub532gpa --scope blind
"""

import argparse
import json
from pathlib import Path

C2P_CELL = r'''# ===== Ours (C2P): popularity-backed rank-1 swap =====
# A same-formula challenger in the final top C2P_K (other tautomer-canonical IK14) takes rank 1, the leader rank 2,
# when ln(1+PubMed) of the challenger exceeds the leader's by >= C2P_D and the e160 neural fusion (V10/V9/CP/V11,
# z over the same-formula members) prefers the leader by <= C2P_M. Lists at or above the library guard and lists the
# c2a cell swapped are skipped; at most C2P_CAP lists, largest PubMed gap first. Leak-free CV: 36 swaps, 30 fixes,
# 0 breaks (control 11 / 7 / 0). Fail-closed; dry run in the commit.
C2P_ON = True
C2P_SCOPE = '__SCOPE__'
C2P_D = __D__
C2P_M = __M__
C2P_K = __K__
C2P_CAP = __CAP__
C2P_GUARD = 0.80
C2P_START_MAX_H = 8.75


def _c2p_prior_dir():
    import glob as _g, os as _o
    pats = ['/kaggle/input/*/pc_lpmid.npy', '/kaggle/input/*/*/pc_lpmid.npy', '/kaggle/input/*/*/*/pc_lpmid.npy',
            '/kaggle/input/*/*/*/*/pc_lpmid.npy']
    for p in pats:
        for f in sorted(_g.glob(p)):
            d = _o.path.dirname(f)
            if _o.path.isfile(_o.path.join(d, 'pc_ik14.npy')):
                return d
    return None


def _c2p_lookup(keys, d):
    """Max ln(1+PubMed) per IK14 over the tier and its delta/growth supplements; absent keys are left out."""
    import os as _o
    import numpy as _np
    want = _np.array(sorted(k for k in keys if k), dtype='S14')
    out = {}
    if not len(want):
        return out
    for pre in ('', 'delta_', 'growth_'):
        pi, pl = _o.path.join(d, pre + 'pc_ik14.npy'), _o.path.join(d, pre + 'pc_lpmid.npy')
        if not (_o.path.isfile(pi) and _o.path.isfile(pl)):
            continue
        ik, lp = _np.load(pi, mmap_mode='r'), _np.load(pl, mmap_mode='r')
        step = 10_000_000
        for i in range(0, len(ik), step):
            blk = _np.asarray(ik[i:i + step])
            for j in _np.nonzero(_np.isin(blk, want))[0]:
                k, v = blk[j].decode(), float(lp[i + j])
                if _np.isfinite(v) and v > out.get(k, -1.0):
                    out[k] = v
    return out


def _c2p_ik(s):
    try:
        from rdkit import Chem
        m = Chem.MolFromSmiles(s) if s else None
        return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception:
        return None


def _c2p_lists(final, S, lib, guard, formula, key, scope, k, done):
    """Lists that may swap: (mid, same-formula members of the top k with the leader first, fused neural score)."""
    N = [S.get(n) or {} for n in _C2_NEURAL]
    ice, gl = S.get('_ice_out') or {}, S.get('_gl_out') or {}
    st, out = _c2c.Counter(), []
    for mid, L0 in final.items():
        L = list(dict.fromkeys(L0[:25]))
        if len(L) < 2 or L[0] in _C2_BAD:
            continue
        st['lists'] += 1
        if mid in done:
            st['c2a_swapped'] += 1
            continue
        has_ice = any(v is not None for v in (ice.get(mid) or {}).values()) or \
            any(v is not None for v in (gl.get(mid) or {}).values())
        if scope == 'blind' and has_ice:
            st['ice_covered'] += 1
            continue
        if guard is not None and lib.get(mid, 0.0) >= guard:
            st['lib_guarded'] += 1
            continue
        N4 = [d.get(mid) or {} for d in N]
        if not all(N4):
            st['neural_missing'] += 1
            continue
        fl = formula(L[0])
        same = [L[0]] + [s for s in L[1:k] if s not in _C2_BAD and fl and formula(s) == fl]
        if len(same) < 2:
            st['no_isomer'] += 1
            continue
        Z = [_c2_z(same, d) for d in N4]
        fused = {s: sum(l * z[s] for l, z in zip(_C2_LAMS_A, Z)) for s in same}
        if not _c2m.isfinite(fused[L[0]]):
            st['leader_unscored'] += 1
            continue
        st['with_isomer'] += 1
        out.append((mid, same, fused))
    return out, st


def _c2p_pick(rows, lp_of, key, D, M, cap):
    """rows from _c2p_lists; lp_of(smiles) -> ln(1+PubMed) (0 when unknown). Returns (picks, stats)."""
    st = _c2c.Counter()
    picks = []
    for mid, same, fused in rows:
        lead = same[0]
        kl, pl = key(lead), lp_of(lead)
        if kl is None:
            st['leader_key_none'] += 1
            continue
        best = None
        for c in same[1:]:
            f = fused.get(c)
            if f is None or not _c2m.isfinite(f) or fused[lead] - f > M:
                continue
            gap = lp_of(c) - pl
            if gap < D:
                continue
            kc = key(c)
            if kc is None or kc == kl:
                continue
            if best is None or gap > best[0]:
                best = (gap, c, fused[lead] - f)
        if best is None:
            st['no_pick'] += 1
            continue
        picks.append(dict(mid=mid, lead=lead, chal=best[1], gap=round(best[0], 4), zgap=round(best[2], 4)))
    picks.sort(key=lambda e: (-e['gap'], e['zgap'], e['mid']))
    st['candidates'] = len(picks)
    picks = picks[:cap]
    st['picked'] = len(picks)
    return picks, st


def _c2p_run(work='/kaggle/working'):
    import json as _j, os as _o, time as _t, collections as _c
    import pandas as _pd
    rerun = bool(globals().get('IS_RERUN'))
    el = (_t.time() - float(globals()['NB_T0'])) / 3600
    audit = {'rerun': rerun, 'session_h': round(el, 3), 'scope': C2P_SCOPE, 'D': C2P_D, 'M': C2P_M, 'K': C2P_K,
             'cap': C2P_CAP}
    if rerun and el > C2P_START_MAX_H:
        print(f'[c2p] NO CHANGE: session {el:.2f} h', flush=True)
        return audit
    S = globals().get('_C2_E160_STATE')
    if not isinstance(S, dict):
        print(f'[c2p] NO CHANGE: e160 state {type(S).__name__}', flush=True)
        return audit
    pdir = _c2p_prior_dir()
    if pdir is None:
        raise RuntimeError('PubMed prior arrays not found under /kaggle/input')
    sub_path = _o.path.join(work, 'submission.csv')
    sub = _pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'], list(sub.columns)
    ids = [str(m) for m in sub.molecule_id]
    final = {m: [t for t in x.split(';') if t] for m, x in zip(ids, sub.smiles)}
    formula, key = _c2_chem()
    lib = _c2_libmax(work, globals())
    guard = C2P_GUARD if rerun else None
    done = set()
    ap = _o.path.join(work, 'c2a_real_audit.json')
    if _o.path.isfile(ap):
        a = _j.load(open(ap))
        if not a.get('fallback_unchanged'):
            done = {str(e['mid']) for e in (a.get('fired') or [])}
    elif rerun:
        raise RuntimeError('c2a audit missing: cannot tell which lists c2a swapped')
    rows, st0 = _c2p_lists(final, S, lib, guard, formula, key, C2P_SCOPE, C2P_K, done)
    t0 = _t.time()
    iks = {s: {_c2p_ik(s), key(s)} - {None} for _, same, _ in rows for s in same}
    lp = _c2p_lookup(set().union(*iks.values()) if iks else set(), pdir)
    audit['prior_s'] = round(_t.time() - t0, 1)
    audit['prior_hits'] = len(lp)
    lp_of = lambda s: max([lp.get(k, 0.0) for k in iks.get(s, ())] + [0.0])
    picks, st = _c2p_pick(rows, lp_of, key, C2P_D, C2P_M, C2P_CAP)
    audit.update(prior_dir=pdir, c2a_done=len(done), list_stats=dict(st0), stats=dict(st),
                 picks=[dict(p, rank=final[p['mid']].index(p['chal']) + 1) for p in picks])
    sw = {p['mid']: (p['lead'], p['chal']) for p in picks}
    def _sw(m, x):
        if m not in sw:
            return x
        L = [t for t in x.split(';') if t]
        lead, chal = sw[m]
        assert L[0] == lead and chal in L[1:], (m, lead, chal)
        return ';'.join([chal, lead] + [t for t in L[1:] if t != chal])
    res = sub.assign(smiles=[_sw(m, x) for m, x in zip(ids, sub.smiles)])
    for a, b in zip(sub.smiles, res.smiles):
        assert _c.Counter(a.split(';')) == _c.Counter(b.split(';'))
    audit['changed'] = int(sum(a != b for a, b in zip(sub.smiles, res.smiles)))
    assert audit['changed'] == len(sw)
    _j.dump(audit, open(_o.path.join(work, 'c2p_audit.json'), 'w'), indent=1, default=str)
    if not rerun or not sw:
        print(f'[c2p] {"commit dry run" if not rerun else "NO CHANGE"}: would swap {len(sw)} | {_j.dumps(audit, default=str)}', flush=True)
        return audit
    sub.to_csv(_o.path.join(work, 'submission_pre_c2p.csv'), index=False)
    tmp = sub_path + '.c2p_tmp'
    res.to_csv(tmp, index=False)
    assert _pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    _o.replace(tmp, sub_path)
    print(f'[c2p] swap written: {len(sw)} | {_j.dumps(audit, default=str)}', flush=True)
    return audit


if C2P_ON and __name__ != 'c2p_test':
    try:
        _c2p_run()
    except Exception:
        import traceback as _c2ptb
        _c2ptb.print_exc()
        if not globals().get('IS_RERUN'):
            raise
        print('[c2p] unexpected error: submission.csv left unchanged', flush=True)
'''


def cell(scope: str, cap: int, d: float = 2.0, m: float = 1.0, k: int = 10) -> str:
    return (C2P_CELL.replace("__SCOPE__", scope).replace("__CAP__", str(cap)).replace("__D__", str(d))
            .replace("__M__", str(m)).replace("__K__", str(k)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src_dir", type=Path)
    ap.add_argument("dst_dir", type=Path)
    ap.add_argument("name")
    ap.add_argument("--scope", choices=("blind", "all"), required=True)
    ap.add_argument("--cap", type=int, default=20)
    ap.add_argument("--d", type=float, default=2.0, help="min ln(1+PubMed) gap challenger - leader")
    ap.add_argument("--m", type=float, default=1.0, help="max fused neural z gap leader - challenger")
    ap.add_argument("--k", type=int, default=10, help="challengers come from the final top k")
    a = ap.parse_args()
    meta = json.loads((a.src_dir / "kernel-metadata.json").read_text())
    nb = json.loads((a.src_dir / meta["code_file"]).read_text())
    code = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
    neon = [i for i in code if "run_neon17_e160_12arch_fdb_fusion" in "".join(nb["cells"][i]["source"])]
    if len(neon) != 1:
        raise ValueError(f"expected one neon17 cell, found {len(neon)}")
    at = neon[0] + 1
    if "C2X_ON" in "".join(nb["cells"][at]["source"]):
        at += 1                                              # after the C2X cell when the base has one
    src = cell(a.scope, a.cap, a.d, a.m, a.k)
    compile(src, "c2p", "exec")
    nb["cells"].insert(at, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src})
    a.dst_dir.mkdir(parents=True, exist_ok=True)
    meta.update(id=f"maltintas/casmi-mogoltavuk-{a.name}", title=f"casmi-mogoltavuk-{a.name}", code_file=f"{a.name}.ipynb")
    (a.dst_dir / meta["code_file"]).write_text(json.dumps(nb, indent=1))
    (a.dst_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(a.name, "ok", a.scope, a.cap, a.d, a.m, a.k)


if __name__ == "__main__":
    main()
