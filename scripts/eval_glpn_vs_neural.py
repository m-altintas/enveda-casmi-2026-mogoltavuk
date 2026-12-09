"""Leak-free offline comparison of GLPN (GLACIER-PosNeg fine-tune) vs the four e160 neural isomer scorers.

Test set: TimNP-CV-500 molecules (held out from jnliang's Stage-1 CV checkpoints) in identity folds 0 / 1 (held
out from GLPN fold0 / fold1), scored on their timsTOF spectra from train.parquet (all adducts).
Candidates: true + 24 hard same-formula decoys (pool_meta, tautomer-canonical key != true key): 255 same-formula
decoys drawn with rng(20261130) as in build_timnp_cv500.py, then the CV V7-G_XINST Top-24 (build_cv_v7g_top25_cache).

    python scripts/eval_glpn_vs_neural.py build [--limit 5]
    python scripts/eval_glpn_vs_neural.py neural
    python scripts/eval_glpn_vs_neural.py gl          # base GLACIER, kernel H1N1 policy (gl_fuse.run_gl)
    python scripts/eval_glpn_vs_neural.py glpn        # GLPN fold models, per-spectrum entropy sims
    python scripts/eval_glpn_vs_neural.py report

Views: `full` (all spectra), `neg` (negative spectra only; molecules with any), `nomh` (all spectra except [M+H]+;
molecules with a remaining positive spectrum) -- the last two simulate negative-only and ICE-blind test molecules.
"""

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"
OUT = ROOT / "results" / "glpn_eval"
GL_PKG = EXT / "glacier_pkg"
REF_GL = ROOT / "ref" / "datasets" / "casmi26-glacier"
REF_ICE = ROOT / "ref" / "datasets" / "casmi26-iceberg"
SITE = ROOT / "build" / "fmk_work" / "site"
GLPN_CK = {f: EXT / "glpn" / f"fold{f}" / f"glacier_posneg_fold{f}" / f"glacier_posneg_fold{f}.pt" for f in (0, 1)}
QCOLS = ["inchikey14", "ingest_lib", "instrument_type", "adduct", "ionization_mode", "precursor_mz", "ms2_mzs",
         "ms2_normalized_intensities", "collision_energy_ev", "collision_energy_orig", "collision_energy_orig_units",
         "normalized_smiles"]
N_DECOYS, N_POOL, SEED = 24, 255, 20261130
VIEWS = ("full", "neg", "nomh")
log = logging.getLogger("glpn_eval")


# ------------------------------------------------------------------------------------------------ data -----------
def view_rows(q: pd.DataFrame, view: str) -> pd.DataFrame:
    if view == "full":
        return q
    if view == "neg":
        return q[q.ionization_mode == "negative"]
    r = q[q.adduct != "[M+H]+"]
    has_pos = r[r.ionization_mode == "positive"].molecule_id.unique()
    return r[r.molecule_id.isin(has_pos)]


def load_inputs(limit: int = 0):
    q = pd.read_parquet(OUT / "queries.parquet")
    c = pd.read_parquet(OUT / "cands.parquet")
    if limit:
        keep = c.molecule_id.drop_duplicates().iloc[:limit]
        q, c = q[q.molecule_id.isin(keep)], c[c.molecule_id.isin(keep)]
    lists = {m: list(g.sort_values("pos").smiles) for m, g in c.groupby("molecule_id", sort=False)}
    return q, c, lists


def cmd_build(a) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from casmi.abo.chem import score_key
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    import glpn_eval_neural as nn

    cv = pd.read_csv(EXT / "jnliang" / "training-code" / "timnp_cv500_inchikey14.csv")
    st = pd.read_parquet(EXT / "identity_folds" / "structures.parquet", columns=["inchikey14", "fold_identity"])
    st = st.drop_duplicates("inchikey14")
    mols = cv.merge(st, on="inchikey14")
    mols = mols[mols.fold_identity.isin([0, 1])].reset_index(drop=True)
    t = pd.read_parquet(ROOT / "data" / "raw" / "train.parquet", columns=QCOLS)
    q = t[(t.instrument_type == "timsTOF") & t.inchikey14.isin(mols.inchikey14)].reset_index(drop=True)
    q.insert(0, "molecule_id", q.inchikey14.astype(str))
    q.insert(1, "spec_id", np.arange(len(q)))
    mols = mols[mols.inchikey14.isin(q.molecule_id)].reset_index(drop=True)
    if a.limit:
        mols = mols.iloc[: a.limit]
        q = q[q.molecule_id.isin(mols.inchikey14)]
    log.info("%d molecules (fold0 %d, fold1 %d), %d timsTOF spectra", len(mols), (mols.fold_identity == 0).sum(),
             (mols.fold_identity == 1).sum(), len(q))

    pool = pd.read_parquet(EXT / "abo-v2-pool" / "pool_meta.parquet", columns=["key", "smiles", "formula"])
    by_f = {f: g for f, g in pool.groupby("formula")}
    rng = np.random.default_rng(SEED)
    pre, info = {}, {}
    for r in mols.itertuples(index=False):
        sm = q.loc[q.molecule_id == r.inchikey14, "normalized_smiles"].mode().iloc[0]
        form = rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(sm))
        tk = score_key(sm)
        g = by_f.get(form, pool.iloc[:0])
        g = g[(g.key != tk) & (g.key != r.inchikey14)]
        idx = np.arange(len(g)); rng.shuffle(idx)
        dec = g.iloc[idx[:N_POOL]]
        pre[r.inchikey14] = [sm] + list(dec.smiles)
        info[r.inchikey14] = dict(true_smiles=sm, formula=form, true_key=tk, n_same_formula=len(g),
                                  fold=int(r.fold_identity), dec_keys=dict(zip(dec.smiles, dec.key)))
    C = nn.Caches()
    for cs in pre.values():
        C.add(cs, frags=False)
    qrows = {m: list(g.itertuples(index=False)) for m, g in q.groupby("molecule_id", sort=False)}
    t0 = time.time()
    ret = nn.v7g_retrieval(pre, qrows, C)
    log.info("V7-G retrieval on %d lists in %.0fs", len(ret), time.time() - t0)
    rows, ranks = [], []
    for mid, cs in pre.items():
        sc = ret.get(mid, {})
        dec = sorted(cs[1:], key=lambda s: -(sc.get(s) if sc.get(s) is not None else -1e9))[:N_DECOYS]
        tv = sc.get(cs[0])
        ranks.append(1 + sum((sc.get(s) or -1e9) >= tv for s in cs[1:]) if tv is not None else np.nan)
        for pos, s in enumerate([cs[0]] + dec):
            rows.append(dict(molecule_id=mid, pos=pos, smiles=s, is_true=pos == 0, v7g=sc.get(s),
                             key=info[mid]["true_key"] if pos == 0 else info[mid]["dec_keys"][s],
                             formula=info[mid]["formula"], fold=info[mid]["fold"],
                             n_pool_same_formula=info[mid]["n_same_formula"]))
    c = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    q.drop(columns=["normalized_smiles"]).to_parquet(OUT / "queries.parquet", index=False)
    c.to_parquet(OUT / "cands.parquet", index=False)
    rk = np.array(ranks, dtype=float)
    log.info("lists: median size %d, <25: %d; V7-G rank of true among %d: median %.0f, top-25 %.2f",
             int(c.groupby("molecule_id").size().median()), int((c.groupby("molecule_id").size() < 25).sum()),
             N_POOL + 1, np.nanmedian(rk), np.nanmean(rk <= 25))


def cmd_neural(a) -> None:
    import glpn_eval_neural as nn

    q, c, lists = load_inputs(a.limit)
    C = nn.Caches()
    t0 = time.time()
    for cs in lists.values():
        C.add(cs)
    log.info("graph/fragment caches for %d smiles in %.0fs", len(C.g), time.time() - t0)
    rows = []
    for view in VIEWS:
        vq = view_rows(q, view)
        qrows = {m: list(g.itertuples(index=False)) for m, g in vq.groupby("molecule_id", sort=False)}
        vl = {m: cs for m, cs in lists.items() if m in qrows}
        for name, fn in (("v10", nn.score_v10), ("v9", nn.score_v9), ("cp", nn.score_cp), ("v11", nn.score_v11)):
            t0 = time.time()
            out = fn(vl, qrows, C)
            rows += [(m, s, view, name, v) for m, d in out.items() for s, v in d.items()]
            log.info("%s %s: %d lists in %.0fs", view, name, len(out), time.time() - t0)
    pd.DataFrame(rows, columns=["molecule_id", "smiles", "view", "scorer", "score"]).to_parquet(
        OUT / f"scores_neural{'_smoke' if a.limit else ''}.parquet", index=False)


# ------------------------------------------------------------------------------------------- base GLACIER --------
_FW_PROTON, _FW_NH4, _FW_H2O, _FW_CUT = 1.007276, 18.033823, 18.010565, 1.5


def _fw_keep_below(sp, cut):  # verbatim e160
    keep = [(float(m), float(i)) for m, i in zip(sp.get('mz') or [], sp.get('it') or []) if float(m) < cut]
    if not keep or not any(i > 0 for _, i in keep):
        return None
    return [m for m, _ in keep], [i for _, i in keep]


def _fw_proxy(sp):  # verbatim e160
    if not isinstance(sp, dict) or sp.get('mode') != 'positive':
        return None
    try:
        prec = float(sp['prec'])
    except Exception:
        return None
    if not math.isfinite(prec):
        return None
    ad = sp.get('adduct')
    if ad == '[M+NH4]+':
        M = prec - _FW_NH4
        cut = M + _FW_PROTON - _FW_CUT
    elif ad == '[M-H2O+H]+':
        M = prec + _FW_H2O - _FW_PROTON
        cut = prec - _FW_CUT
    else:
        return None
    k = _fw_keep_below(sp, cut)
    if k is None:
        return None
    out = dict(sp)
    out.update(mz=k[0], it=k[1], prec=M + _FW_PROTON, adduct='[M+H]+', mode='positive')
    return out


def _fw_gl_items_h1n1(items_cov, items_all):  # verbatim e160 (stats dropped)
    out = []
    for ic, ia in zip(items_cov, items_all):
        assert ic['mid'] == ia['mid'], 'item order'
        sp = list(ic['spectra'])
        real_h = [s for s in ia['spectra'] if s.get('mode') == 'positive' and s.get('adduct') == '[M+H]+']
        prox = [p for p in (_fw_proxy(s) for s in ia['spectra']) if p is not None]
        sp = real_h if real_h else prox
        out.append(dict(ic, spectra=sp))
    return out


def cmd_gl(a) -> None:
    sys.path[:0] = [str(REF_ICE), str(REF_GL)]
    import fuse
    import gl_fuse

    q, c, lists = load_inputs(a.limit)
    rows = []
    for view in ("full", "nomh"):
        vq = view_rows(q, view)
        vl = {m: cs for m, cs in lists.items() if m in set(vq.molecule_id)}
        items = _fw_gl_items_h1n1(fuse.build_ice_input(vq, vl, covered_only=True),
                                  fuse.build_ice_input(vq, vl, covered_only=False))
        items = [it for it in items if it["spectra"]]
        t0 = time.time()
        out = gl_fuse.run_gl(str(REF_GL), items, workdir=str(OUT / f"gl_work_{view}"), device="cuda", budget_s=0.0,
                             site=str(SITE), wheels=str(REF_ICE / "wheels"), log=None)
        rows += [(m, s, view, "gl", v) for m, d in out.items() for s, v in (d or {}).items()]
        log.info("gl %s: %d items, %d scored lists in %.0fs", view, len(items),
                 sum(any(v is not None for v in d.values()) for d in out.values()), time.time() - t0)
    pd.DataFrame(rows, columns=["molecule_id", "smiles", "view", "scorer", "score"]).to_parquet(
        OUT / f"scores_gl{'_smoke' if a.limit else ''}.parquet", index=False)


# -------------------------------------------------------------------------------------------------- GLPN ---------
def _glpn_env():
    """= train_glacier_posneg.setup_glacier_env without the Kaggle wheel install (local site has RDKit 2025.03)."""
    import importlib
    import tempfile
    import types
    import warnings
    for p in reversed([str(GL_PKG / "shim"), str(GL_PKG / "src"), str(SITE)]):
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    sys.path.insert(0, str(GL_PKG))
    import gl_runner
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    for name in ("ms_pred.common.plot_utils", "ms_pred.nn_utils.tune_utils", "ms_pred.nn_utils.base_hyperopt"):
        sys.modules[name] = types.ModuleType(name)
    for fn in ("plot_mol_as_vector", "plot_compare_ms", "plot_ms"):
        setattr(sys.modules["ms_pred.common.plot_utils"], fn, lambda *x, **k: None)
    missing = []
    for m in ("pygmtools", "h5py", "multiprocess", "platformdirs"):
        try:
            importlib.import_module(m)
        except BaseException:
            for k in [k for k in list(sys.modules) if k.split(".")[0] == m]:
                del sys.modules[k]
            missing.append(m)
    if missing:
        sys.meta_path.insert(0, gl_runner._StubFinder(missing))
    import ms_pred.common.chem_utils as cu
    cache_root = Path(tempfile.gettempdir()) / "posneg_ms_pred_cache"
    cu.user_cache_dir = lambda name, *x, **k: str(cache_root / name)
    import rdkit
    log.info("GLPN env: rdkit %s from %s", rdkit.__version__, rdkit.__file__)
    return gl_runner


def _glpn_model(gl_runner, ckpt, dev):
    import torch
    from ms_pred.glacier import joint_model as gl_jm
    raw = torch.load(ckpt, map_location="cpu", weights_only=True)
    hp = {k: v for k, v in dict(raw["hyper_parameters"]).items() if not str(k).startswith("_")}
    gl_runner._align_onehot_tables(raw["state_dict"])
    m = gl_jm.JointModel(**hp)
    m.load_state_dict(raw["state_dict"], strict=True)
    return m.to(dev).eval()


def _glpn_queries(gl_runner, q: pd.DataFrame):
    """Per-spectrum records exactly as prepare_all_polarity_data + evaluate_val_isomers build them."""
    sys.path.insert(0, str(EXT / "glpn" / "fold0"))
    from train_glacier_posneg import ADDUCT_MAP, ELECTRON_MASS, NEG_ADDUCTS, clean_target_peaks
    recs = []
    for r in q.itertuples(index=False):
        ad0 = str(r.adduct).strip()
        if ad0 not in ADDUCT_MAP:
            continue
        ad = ADDUCT_MAP[ad0]
        prec = float(r.precursor_mz)
        if not np.isfinite(prec) or prec <= 50.0:
            continue
        mz = np.asarray(r.ms2_mzs, dtype=np.float64); it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
        lib = str(r.ingest_lib).lower()
        if ad not in NEG_ADDUCTS and ("enveda-180" in lib or "e180" in lib):
            mz = mz - ELECTRON_MASS; prec = prec - ELECTRON_MASS
        meta = {"ce_ev": r.collision_energy_ev, "ce_orig": r.collision_energy_orig,
                "ce_units": r.collision_energy_orig_units, "instrument": r.instrument_type}
        ce = gl_runner.ce_bucket(gl_runner.spectrum_ce(meta))
        ce = 30.0 if not np.isfinite(ce) else ce
        peaks = clean_target_peaks(mz, it, prec, max_peaks=128)
        if peaks is None:
            continue
        qm, qp = gl_runner.prep_query(peaks[:, 0].astype(np.float64), peaks[:, 1].astype(np.float64),
                                      gl_runner.FLOOR, gl_runner.TOPK, gl_runner.POWER, gl_runner.ENTW)
        if len(qm):
            recs.append((r.molecule_id, int(r.spec_id), ad, gl_runner.instr_token(meta), float(ce), qm, qp))
    return recs


def _glpn_predict(gl_runner, model, jobs, dev, bs_max):
    """{(csmi, ad, instr, ce): prepped prediction}; forward + _assemble_spec_frag as evaluate_val_isomers."""
    import torch
    from ms_pred.glacier import dataset as gl_ds
    fz = gl_runner.Featurizer(model, cache=4096)
    collate = gl_ds.IntenDataset.collate_fn
    heavy = {j: gl_runner._CANON[j[0]][1] if j[0] in gl_runner._CANON else 0 for j in jobs}
    todo = sorted(jobs, key=lambda j: (heavy[j], j))
    cache, i, t0, bs_cap = {}, 0, time.time(), bs_max
    while i < len(todo):
        bs = gl_runner.batch_size_for(max(heavy[j] for j in todo[i:i + bs_cap]), bs_cap, bs_cap * 1600)
        chunk = todo[i:i + bs]
        items, ok = [], []
        for j in chunk:
            try:
                items.append(fz.item(j[0], j[1], j[3], j[2])); ok.append(j)
            except Exception:
                continue
        try:
            if items:
                with torch.no_grad():
                    b = gl_runner._batch_to_device(collate(items), dev)
                    pred = model.forward(
                        b["graphormer_input"], b["num_atoms"], b["adducts"], b["collision_engs"],
                        root_form_vecs=b["root_form_vecs"], masses=b["masses"],
                        adduct_mass_shifts=b["adduct_mass_shifts"], atom_form_vecs=b["atom_form_vecs"],
                        adj_matrices=b["adj_matrices"], atom_hs=b["atom_hs"], total_hs=b["total_hs"],
                        instruments=b["instruments"] if model.embed_instrument else None,
                        include_magma=False, is_decoy=True)
                    raw = model._assemble_spec_frag(pred, b["adduct_mass_shifts"])["spec"]
                for j, s in zip(ok, raw):
                    mz_p, it_p = gl_runner.post(s.float().cpu().numpy())
                    if len(mz_p):
                        cache[j] = gl_runner.prep_query(mz_p.astype(np.float64), it_p.astype(np.float64), gl_runner.FLOOR,
                                                        gl_runner.TOPK, gl_runner.POWER, gl_runner.ENTW)
            i += len(chunk)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower() or bs_cap == 1:
                raise
            torch.cuda.empty_cache(); bs_cap = max(1, bs_cap // 2)
            log.info("OOM -> batch cap %d", bs_cap)
        if (i // max(bs, 1)) % 50 == 0:
            log.info("  predicted %d/%d (%.0fs)", i, len(todo), time.time() - t0)
    return cache


def cmd_glpn(a) -> None:
    gl_runner = _glpn_env()
    import torch
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    q, c, lists = load_inputs(a.limit)
    canon = {s: gl_runner.canon(s) for s in c.smiles.unique()}
    for s in canon:
        gl_runner.smiles_ok(s)
    for cs in canon.values():
        if cs is not None:
            gl_runner.smiles_ok(cs)
    recs = _glpn_queries(gl_runner, q)
    fold = c.drop_duplicates("molecule_id").set_index("molecule_id").fold.to_dict()
    rows = []
    for f in (0, 1):
        fr = [r for r in recs if fold[r[0]] == f]
        jobs = {(canon[s], ad, ins, ce) for (m, _, ad, ins, ce, _, _) in fr for s in lists[m] if canon[s] is not None}
        t0 = time.time()
        model = _glpn_model(gl_runner, GLPN_CK[f], dev)
        cache = _glpn_predict(gl_runner, model, jobs, dev, a.bs)
        log.info("fold%d: %d spectra, %d jobs, %d predicted in %.0fs", f, len(fr), len(jobs), len(cache), time.time() - t0)
        for m, sid, ad, ins, ce, qm, qp in fr:
            for s in lists[m]:
                pr = cache.get((canon[s], ad, ins, ce)) if canon[s] is not None else None
                v = float(gl_runner.entropy_sim(qm, qp, pr[0], pr[1], gl_runner.TOL, gl_runner.PPM)) if pr is not None else np.nan
                rows.append((m, sid, s, v))
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()
    pd.DataFrame(rows, columns=["molecule_id", "spec_id", "smiles", "sim"]).to_parquet(
        OUT / f"glpn_spec_sims{'_smoke' if a.limit else ''}.parquet", index=False)


# ------------------------------------------------------------------------------------------------ report ---------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["build", "neural", "gl", "glpn", "report"])
    ap.add_argument("--limit", type=int, default=0, help="first N molecules only (smoke test)")
    ap.add_argument("--bs", type=int, default=16, help="GLPN max batch")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="report: read *_smoke score files")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if a.cmd == "report":
        from glpn_eval_report import report
        report(OUT, a.smoke)
    else:
        globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
