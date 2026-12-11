"""C2X arm: extend sanpier's neural rank-1 swap (arm a, ICE-blind lists) past its cap of 15, but only where
cosmorin's eight neon17 scorers back the challenger.

The C2 cell fires on the 15 ICE-blind lists with the largest agreed margin (all four e160 neural scorers rank the
challenger above the leader). banany's arms show that simply firing more (3-of-4 + cap 40) loses 0.004. Here the
next lists in the same order (same `_c2_neural`, same library guard) swap only when at least C2X_MIN_AGREE of the
neon17 models that scored both rank the challenger above the leader, up to C2X_EXTRA lists.

Two edits to a pub532-family notebook:
  1. the neon17 cell exports its per-model scores (`_NEON17_SCORES`: {model: {mid: {smiles: score}}}, FP-valid only);
  2. a new cell after neon17 (before the final proof cell) runs the extension, fail-closed, dry run in the commit.

    python scripts/build_c2x_arm.py build/kernel_pub532g build/kernel_pub532x pub532x
"""

import argparse
import json
from pathlib import Path

NEON_ANCHOR = '    audit["all_eight_self_ok"] = (len(used_weights) == 8)\n'
NEON_EXPORT = '''    try:  # ours (C2X): per-model scores for the extended rank-1 swap
        globals()["_NEON17_SCORES"] = {
            nm: {m: {s: float(x) for s, x, ok in zip(all_cands_by_mid[m][:25], v, fp_by_mol[m][1]) if ok and np.isfinite(x)}
                 for m, v in d.items()}
            for nm, d in model_scores.items()}
    except Exception as _e:
        globals()["_NEON17_SCORES"] = None
        print(f"[neon17_12arch] C2X export failed: {_e!r}", flush=True)
'''

C2X_CELL = r'''# ===== Ours (C2X): neural rank-1 swap past the cap, only where the neon17 scorers agree =====
# Same eligible lists and order as the c2a cell (arm a, ICE-blind, library guard 0.825); the lists c2a already swapped
# are skipped; the next ones swap (challenger to rank 1, leader to rank 2) when >= C2X_MIN_AGREE of the neon17 models
# that scored both put the challenger above the leader (and at least C2X_MIN_MODELS scored both). Fail-closed.
C2X_ON = True
C2X_EXTRA = 10
C2X_MIN_AGREE = 6
C2X_MIN_MODELS = 6
C2X_START_MAX_H = 8.85


def _c2x_pick(elig, done, neon, final, extra, min_agree, min_models):
    """elig: _c2_neural rows (sorted); done: mids c2a swapped; neon: {model: {mid: {smiles: score}}}.
    Returns (picks [(row, n_agree, n_models)], stats)."""
    st = {'eligible': len(elig), 'already_swapped': 0, 'leader_moved': 0, 'no_neon': 0, 'too_few_models': 0, 'disagree': 0}
    picks = []
    for e in elig:
        mid = e['mid']
        if mid in done:
            st['already_swapped'] += 1
            continue
        L = final.get(mid) or []
        if not L or L[0] != e['lead'] or e['chal'] not in L[1:25]:
            st['leader_moved'] += 1
            continue
        pairs = [(d[mid][e['chal']], d[mid][e['lead']]) for d in neon.values()
                 if mid in d and e['chal'] in d[mid] and e['lead'] in d[mid]]
        if not pairs:
            st['no_neon'] += 1
            continue
        if len(pairs) < min_models:
            st['too_few_models'] += 1
            continue
        n_agree = sum(c > l for c, l in pairs)
        if n_agree < min_agree:
            st['disagree'] += 1
            continue
        picks.append((e, n_agree, len(pairs)))
        if len(picks) >= extra:
            break
    st['picked'] = len(picks)
    return picks, st


def _c2x_run(work='/kaggle/working'):
    import json as _j, os as _o, time as _t, collections as _c
    import pandas as _pd
    rerun = bool(globals().get('IS_RERUN'))
    el = (_t.time() - float(globals()['NB_T0'])) / 3600
    audit = {'rerun': rerun, 'session_h': round(el, 3), 'extra': C2X_EXTRA, 'min_agree': C2X_MIN_AGREE}
    if rerun and el > C2X_START_MAX_H:
        print(f'[c2x] NO CHANGE: session {el:.2f} h', flush=True)
        return audit
    neon = globals().get('_NEON17_SCORES')
    S = globals().get('_C2_E160_STATE')
    if not isinstance(neon, dict) or not neon or not isinstance(S, dict):
        print(f'[c2x] NO CHANGE: neon scores {type(neon).__name__}, e160 state {type(S).__name__}', flush=True)
        return audit
    sub_path = _o.path.join(work, 'submission.csv')
    sub = _pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'], list(sub.columns)
    ids = [str(m) for m in sub.molecule_id]
    final = {m: [t for t in x.split(';') if t] for m, x in zip(ids, sub.smiles)}
    formula, key = _c2_chem()
    lib = _c2_libmax(work, globals())
    guard = C2_LIB_GUARD if rerun else None
    deadline = float(globals()['NB_T0']) + C2_ABORT_H * 3600 if rerun else float('inf')
    elig, st0 = _c2_neural('a', final, S, lib, guard, formula, key, deadline)
    done = set()
    ap = _o.path.join(work, 'c2a_real_audit.json')
    if _o.path.isfile(ap):
        done = {str(e['mid']) for e in (_j.load(open(ap)).get('fired') or [])} if not _j.load(open(ap)).get('fallback_unchanged') else set()
    elif rerun:
        raise RuntimeError('c2a audit missing: cannot tell which lists c2a swapped')
    picks, st = _c2x_pick(elig, done, neon, final, C2X_EXTRA, C2X_MIN_AGREE, C2X_MIN_MODELS)
    audit.update(c2a_done=len(done), neural_stats=dict(st0), stats=st,
                 picks=[dict(mid=e['mid'], rank=final[e['mid']].index(e['chal']) + 1, metric=e['metric'], agree=a, models=n)
                        for e, a, n in picks])
    for e, _, _ in picks:
        assert key(e['lead']) != key(e['chal']), e
    sw = {e['mid']: (e['lead'], e['chal']) for e, _, _ in picks}
    def _sw(m, x):
        if m not in sw:
            return x
        L = [t for t in x.split(';') if t]
        lead, chal = sw[m]
        assert L[0] == lead and chal in L[1:], (m, lead, chal)
        return ';'.join([chal, lead] + [t for t in L[1:] if t != chal])
    res = sub.assign(smiles=[_sw(m, x) for m, x in zip(ids, sub.smiles)])
    for a, b in zip(sub.smiles, res.smiles):
        la, lb = a.split(';'), b.split(';')
        assert _c.Counter(la) == _c.Counter(lb)
        if a != b:
            assert len(set(lb)) == len(lb) and all(lb)
    audit['changed'] = int(sum(a != b for a, b in zip(sub.smiles, res.smiles)))
    assert audit['changed'] == len(sw)
    _j.dump(audit, open(_o.path.join(work, 'c2x_audit.json'), 'w'), indent=1, default=str)
    if not rerun or not sw:
        print(f'[c2x] {"commit dry run" if not rerun else "NO CHANGE"}: would swap {len(sw)} | {_j.dumps(audit, default=str)}', flush=True)
        return audit
    sub.to_csv(_o.path.join(work, 'submission_pre_c2x.csv'), index=False)
    tmp = sub_path + '.c2x_tmp'
    res.to_csv(tmp, index=False)
    assert _pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    _o.replace(tmp, sub_path)
    print(f'[c2x] swap written: {len(sw)} | {_j.dumps(audit, default=str)}', flush=True)
    return audit


if C2X_ON and __name__ != 'c2x_test':
    try:
        _c2x_run()
    except Exception:
        import traceback as _c2xtb
        _c2xtb.print_exc()
        if not globals().get('IS_RERUN'):
            raise
        print('[c2x] unexpected error: submission.csv left as neon17 wrote it', flush=True)
'''


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src_dir", type=Path)
    ap.add_argument("dst_dir", type=Path)
    ap.add_argument("name")
    a = ap.parse_args()
    meta = json.loads((a.src_dir / "kernel-metadata.json").read_text())
    nb = json.loads((a.src_dir / meta["code_file"]).read_text())
    code = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
    neon = [i for i in code if "run_neon17_e160_12arch_fdb_fusion" in "".join(nb["cells"][i]["source"])]
    if len(neon) != 1:
        raise ValueError(f"expected one neon17 cell, found {len(neon)}")
    src = "".join(nb["cells"][neon[0]]["source"])
    if src.count(NEON_ANCHOR) != 1:
        raise ValueError("neon17 anchor not unique")
    nb["cells"][neon[0]]["source"] = src.replace(NEON_ANCHOR, NEON_ANCHOR + NEON_EXPORT)
    compile(C2X_CELL, "c2x", "exec")
    new = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": C2X_CELL}
    nb["cells"].insert(neon[0] + 1, new)
    a.dst_dir.mkdir(parents=True, exist_ok=True)
    meta.update(id=f"maltintas/casmi-mogoltavuk-{a.name}", title=f"casmi-mogoltavuk-{a.name}", code_file=f"{a.name}.ipynb")
    (a.dst_dir / meta["code_file"]).write_text(json.dumps(nb, indent=1))
    (a.dst_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(a.name, "ok")


if __name__ == "__main__":
    main()
