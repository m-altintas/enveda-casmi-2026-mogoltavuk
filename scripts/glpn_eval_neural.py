"""Neural isomer scorers for scripts/eval_glpn_vs_neural.py (leak-free CV checkpoints only).

Inference is copied from the public e160 cell (Cell 35 `_run_e143`, steps 3A-3D) with the Stage-1 CV checkpoints
(`best_validation_*`, `v7_g_xinst_best`) swapped in for the `final_*` ones, which saw the TimNP-CV-500 molecules:
  V10 : best_validation_v10_fwdfrag.pt (kernel: 2-seed final + CV; here CV only)
  V9  : best_validation_v9_fwdfrag.pt
  CP  : best_validation_crossphys.pt on v7_g_xinst_best/final_model.pt
  V11 : best_validation_v11_isomercross.pt (kernel: 0.6 CV + 0.4 final; here CV only)
Also `v7g_retrieval`: the CV V7-G_XINST retrieval score (s_glob + maxsim, quality-attention over spectra) used by
jnliang's build_cv_v7g_top25_cache.py to pick the Top-25 hard candidates.
"""

import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
JN = ROOT / "data" / "external" / "jnliang"
CK = dict(
    v10=JN / "casmi26-scorer-v10-fwdfrag" / "best_validation_v10_fwdfrag.pt",
    v9=JN / "casmi26-scorer-v9-fwdfrag" / "best_validation_v9_fwdfrag.pt",
    cp=JN / "casmi26-scorer-v7-crossphys" / "best_validation_crossphys.pt",
    v7g=JN / "casmi26-scorer-v7-xinst" / "v7_g_xinst_best" / "final_model.pt",
    v11=JN / "casmi26-scorer-v11-isomercross" / "best_validation_v11_isomercross.pt",
)
# same insertion order as the kernel (last inserted = first on sys.path)
for _p in (CK["v11"].parent, CK["v10"].parent, CK["v9"].parent, CK["cp"].parent, CK["v7g"].parent.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import magma_v2_kit as _mk  # noqa: E402
import v6_phys_kit as _v6k  # noqa: E402
import v7_crossphys_kit as _v7c  # noqa: E402
import v7_xinst_kit as _v7k  # noqa: E402
import v9_fwdfrag_kit as _v9k  # noqa: E402
import v10_fwdfrag_kit as _v10k  # noqa: E402
import v11_isomer_crossphys_kit as _v11k  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEV == "cuda"
DTYPE = torch.bfloat16 if (AMP and torch.cuda.is_bf16_supported()) else torch.float16


class Caches:
    def __init__(self):
        self.dummy_g = _v6k.smiles_to_graph("C", max_atoms=96)
        self.g, self.f, self.f255, self.f256, self.f191, self.el, self.ft = {}, {}, {}, {}, {}, {}, {}

    def add(self, cands, frags=True):
        for s in cands:
            if s not in self.g:
                self.g[s] = _v6k.smiles_to_graph(str(s), max_atoms=96)
            if frags and s not in self.f:
                fi = _mk.enumerate_cleavage_v2(str(s), return_masks=True)
                self.f[s] = fi
                mol = Chem.MolFromSmiles(str(s))
                if fi is not None and mol is not None:
                    self.el[s] = np.array([_v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in mol.GetAtoms()][:int(fi["n_atoms"])], dtype=np.uint8)
                else:
                    self.el[s] = np.zeros(1, dtype=np.uint8)

    def graphs(self, cands):
        gs, vg = [], []
        for s in cands:
            g = self.g.get(s)
            gs.append(self.dummy_g if g is None else g)
            vg.append(g is not None)
        return gs, vg


def _formula(s):
    m = Chem.MolFromSmiles(s)
    return rdMolDescriptors.CalcMolFormula(m) if m is not None else ""


def _cond_groups(rows):
    groups = defaultdict(list)
    for r in rows:
        try:
            prec = float(r.precursor_mz)
            if not np.isfinite(prec) or prec <= 0:
                continue
            mz = _v6k.array_value(r.ms2_mzs).astype(np.float64)
            it = _v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)
            if len(mz) != len(it) or len(mz) < 2:
                continue
            ad = str(getattr(r, "adduct", "") or "")
            aid = _v6k.adduct_to_index(ad)
            pol_i = 1 if _v6k.parse_pol(getattr(r, "ionization_mode", ""), ad) >= 0.0 else -1
            cev, cek = _v6k.parse_ce(getattr(r, "collision_energy_ev", None))
            groups[(ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1))].append((mz, it, prec))
        except Exception:
            continue
    return groups


def _cond(net, K, aid, cer, cki, pol_i, prr):
    f = lambda v: torch.full((K,), float(v), dtype=torch.float32, device=DEV)  # noqa: E731
    return net.encode_condition(torch.full((K,), aid, dtype=torch.long, device=DEV), f(cer), f(cki), f(pol_i),
                                torch.ones((K,), dtype=torch.float32, device=DEV), f(prr))


def _frag_tensors(K, mr_l, ff_l, fn_l, Ag, nfeat):
    max_k = max(max(fn_l), 1)
    mret = torch.zeros((K, max_k, Ag), dtype=torch.float32, device=DEV)
    fft = torch.zeros((K, max_k, nfeat), dtype=torch.float32, device=DEV)
    fvt = torch.zeros((K, max_k), dtype=torch.bool, device=DEV)
    for ci in range(K):
        fn = fn_l[ci]
        if fn > 0:
            mret[ci, :fn, :Ag] = torch.from_numpy(mr_l[ci][:, :Ag]).to(DEV)
            fft[ci, :fn] = torch.from_numpy(ff_l[ci]).to(DEV)
            fvt[ci, :fn] = True
    return mret, fft, fvt


@torch.inference_mode()
def score_v10(lists, qrows, C):
    ck = torch.load(CK["v10"], map_location=DEV, weights_only=False)
    net = _v10k.V10TimsFwdFragGPS(ck["cfg"]).to(DEV)
    net.load_state_dict(ck["state_dict"], strict=True); net.eval()
    out = {}
    for mid, cs in lists.items():
        rows = qrows.get(mid, [])[:32]
        gs, vg = C.graphs(cs)
        if not rows or sum(vg) < 2:
            continue
        K = len(cs)
        gb = _v6k.collate_graphs(gs, torch.device(DEV))
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=AMP):
            H, av, gm, adj, ae = net.encode_graphs(gb, edge_drop=0.0)
        Ag = H.shape[1]
        mr_l, ff_l, fm_l, el_l, fn_l = [], [], [], [], []
        for s in cs:
            fi = C.f.get(s)
            if fi is not None and len(fi["mass"]) > 255:
                if s not in C.f255:
                    C.f255[s] = _mk.enumerate_cleavage_v2(str(s), max_frags_out=255, return_masks=True)
                fi = C.f255[s]
            mr, ff, fm, fn = _v10k.build_frag_tensors_v10(fi, max_atoms=Ag, max_frags=256)
            mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); el_l.append(C.el[s]); fn_l.append(fn)
        mret, fft, fvt = _frag_tensors(K, mr_l, ff_l, fn_l, Ag, 11)
        groups = _cond_groups(rows)
        if not groups:
            continue
        tot = np.zeros(K); nsp = 0
        for (ad, aid, cer, cki, pol_i, prr), spl in groups.items():
            _, ch_act = _v10k.get_ion_channel_offsets_v10(ad, pol_i)
            with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=AMP):
                c10 = _cond(net, K, aid, cer, cki, pol_i, prr)
                p = net.predict_from_graph_tokens(H, av, gm, adj, ae, mret, fft, fvt, c10,
                                                  torch.from_numpy(ch_act).to(DEV).unsqueeze(0).expand(K, -1))
            p = p.float().cpu().numpy()
            fg = [_v10k.compute_frag_channel_gate(mr_l[ci], el_l[ci], ch_act)[0] if fn_l[ci] > 0 else None for ci in range(K)]
            for mz, it, prec in spl:
                for ci in range(K):
                    if fn_l[ci] == 0:
                        continue
                    _, c75, _, _ = _v10k.score_forward_v10_multi_metric(
                        mz, it, prec, pol_i, ad, fm_l[ci], fg[ci], p[ci, :fn_l[ci], :],
                        ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002)
                    tot[ci] += c75
                nsp += 1
        if nsp > 0:
            out[mid] = {s: (float(tot[i] / nsp) if vg[i] else None) for i, s in enumerate(cs)}
    del net, ck
    torch.cuda.empty_cache() if DEV == "cuda" else None
    return out


@torch.inference_mode()
def score_v9(lists, qrows, C):
    ck = torch.load(CK["v9"], map_location=DEV, weights_only=False)
    net = _v9k.V9TimsFwdFrag(ck["cfg"]).to(DEV)
    net.load_state_dict(ck["state_dict"], strict=True); net.eval()
    out = {}
    for mid, cs in lists.items():
        rows = qrows.get(mid, [])[:32]
        gs, vg = C.graphs(cs)
        if not rows or sum(vg) < 2:
            continue
        K = len(cs)
        gb = _v6k.collate_graphs(gs, torch.device(DEV))
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=AMP):
            H, av, gm, adj = net.encode_graphs(gb, edge_drop=0.0)
        Ag = H.shape[1]
        mr_l, ff_l, fm_l, fn_l = [], [], [], []
        for s in cs:
            fi = C.f.get(s)
            if fi is not None and len(fi["mass"]) > 256:
                if s not in C.f256:
                    C.f256[s] = _mk.enumerate_cleavage_v2(str(s), max_frags_out=256, return_masks=True)
                fi = C.f256[s]
            mr, ff, fm, fn = _v9k.build_frag_tensors_from_finfo(fi, max_atoms=Ag, max_frags=256)
            mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); fn_l.append(fn)
        mret, fft, fvt = _frag_tensors(K, mr_l, ff_l, fn_l, Ag, 10)
        groups = _cond_groups(rows)
        if not groups:
            continue
        tot = np.zeros(K); nsp = 0
        for (ad, aid, cer, cki, pol_i, prr), spl in groups.items():
            _, ch_act = _v9k.get_ion_channel_offsets(ad, pol_i)
            with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=AMP):
                c9 = _cond(net, K, aid, cer, cki, pol_i, prr)
                p = net.predict_from_graph_tokens(H, av, gm, adj, mret, fft, fvt, c9,
                                                  torch.from_numpy(ch_act).to(DEV).unsqueeze(0).expand(K, -1))
            p = p.float().cpu().numpy()
            for mz, it, prec in spl:
                for ci in range(K):
                    if fn_l[ci] == 0:
                        continue
                    c75, _, _ = _v9k.score_forward_merged_stein_scott(
                        mz, it, prec, pol_i, ad, fm_l[ci], p[ci, :fn_l[ci], :],
                        ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002, mz_pow=0.75)
                    tot[ci] += c75
                nsp += 1
        if nsp > 0:
            out[mid] = {s: (float(tot[i] / nsp) if vg[i] else None) for i, s in enumerate(cs)}
    del net, ck
    torch.cuda.empty_cache() if DEV == "cuda" else None
    return out


def _cp_spectra(rows, P=48, max_n=16, min_peaks=3):
    recs = []
    for r in rows:
        try:
            prec = float(r.precursor_mz)
            if not np.isfinite(prec) or prec <= 0:
                continue
            mz = _v6k.array_value(r.ms2_mzs).astype(np.float64)
            it = _v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)
            if len(mz) != len(it) or len(mz) < min_peaks:
                continue
            add = str(getattr(r, "adduct", "") or "")
            pol_f = _v6k.parse_pol(getattr(r, "ionization_mode", ""), add)
            pol_i = 1 if pol_f >= 0.0 else -1
            cev, cek = _v6k.parse_ce(getattr(r, "collision_energy_ev", None))
            meta4 = _v6k.build_meta_v4(prec, cev, cek, pol_f)
            aid = _v6k.adduct_to_index(add)
            m48, i48 = mz, it
            if len(m48) > P:
                top = np.argsort(-i48)[:P]; top.sort()
                m48, i48 = m48[top], i48[top]
            L = len(m48); pk = np.zeros((P, 4), dtype=np.float32)
            if L > 0:
                pk[:L, 0] = (m48 / 1000.0).astype(np.float32)
                pk[:L, 1] = np.sqrt(np.clip(i48, 0.0, 1.0)).astype(np.float32)
                pk[:L, 2] = (np.log1p(100.0 * np.clip(i48, 0.0, 1.0)) / math.log1p(100.0)).astype(np.float32)
                pk[:L, 3] = (np.maximum(0.0, prec - m48) / 1000.0).astype(np.float32)
            recs.append((pk, L, meta4, aid, m48, i48, prec, pol_i, add))
            if len(recs) >= max_n:
                break
        except Exception:
            continue
    return recs


@torch.inference_mode()
def score_cp(lists, qrows, C):
    gck = torch.load(CK["v7g"], map_location=DEV, weights_only=True)
    gnet = _v7k.V7GraphXInst(gck["cfg"]).to(DEV); gnet.load_state_dict(gck["state_dict"], strict=True); gnet.eval()
    cpck = torch.load(CK["cp"], map_location=DEV, weights_only=False)
    head = _v7c.V7CrossPhysHead(**cpck["cfg"]).to(DEV); head.load_state_dict(cpck["state_dict"], strict=True); head.eval()
    P = 48
    out = {}
    for mid, cs in lists.items():
        recs = _cp_spectra(qrows.get(mid, [])[:32], P=P)
        gs, vg = C.graphs(cs)
        if not recs or sum(vg) < 2:
            continue
        gb = _v6k.collate_graphs(gs, torch.device(DEV))
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=AMP):
            ha, av, _, _, _ = _v7c.extract_v7g_graph_tokens(gnet, gb)
        ha_f = ha.float(); K = len(cs); Ag = ha_f.shape[1]
        unseen = [s for s in cs if s not in C.ft]
        if unseen:
            ft_arr, _ = _v6k.parse_formula_targets([_formula(s) for s in unseen])
            for si, ss in enumerate(unseen):
                C.ft[ss] = ft_arr[si]
        ft_c = torch.from_numpy(np.stack([C.ft[s] for s in cs], axis=0)).to(DEV, dtype=torch.float32)
        x4 = torch.from_numpy(np.stack([v[0] for v in recs])).to(DEV)
        l4 = torch.tensor([v[1] for v in recs], device=DEV, dtype=torch.long)
        m4 = torch.from_numpy(np.stack([v[2] for v in recs])).to(DEV)
        a4 = torch.tensor([v[3] for v in recs], device=DEV, dtype=torch.long)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=AMP):
            hp_b, pv_b, _, _, _, fp_b, ql_b = _v7c.extract_v7g_tokens(gnet, x4, l4, m4, a4)
        wq = torch.softmax(ql_b.float(), dim=0).cpu().numpy()
        sc = np.zeros(K)
        for bi, (pk, L, meta4, aid, m48, i48, prec, pol_i, add) in enumerate(recs):
            fl1 = (fp_b[bi:bi + 1].float() - ft_c).abs().mean(dim=-1)
            pf_np = np.zeros((K, P, Ag, 6), dtype=np.float32)
            pp_np = np.zeros((K, P, 4), dtype=np.float32)
            ms_np = np.zeros((K, 4), dtype=np.float32)
            cm_np = np.zeros((K, 3), dtype=np.float32)
            for ci, s in enumerate(cs):
                fi = C.f.get(s)
                na = min(Ag, int(fi["n_atoms"])) if fi is not None else 0
                ms_np[ci] = list(_mk.score_spectrum_magma_v2(m48, i48, prec, pol_i, add, fi, ppm_sigma=7.0))
                nf = float(len(fi["mass"])) if fi is not None else 0.0
                nr = float(fi["n_rings"]) if fi is not None else 0.0
                cm_np[ci] = [math.log1p(max(na, 1)) / 4.5, math.log1p(nr) / 2.5, math.log1p(nf / max(prec - 55.0, 100.0))]
                if L > 0 and na > 0:
                    pf, pp = _mk.build_peak_atom_cleavage_features(m48, prec, pol_i, add, fi, int(fi["n_atoms"]), ppm_sigma=7.0)
                    pf_np[ci, :L, :na, :] = pf[:, :na, :]; pp_np[ci, :L, :] = pp
            ms_t = torch.from_numpy(ms_np).to(DEV); cm_t = torch.from_numpy(cm_np).to(DEV)
            cphys = torch.cat([ms_t, (fl1.clamp_max(5.0) / 5.0).unsqueeze(-1), cm_t], dim=-1)
            hp_r = hp_b[bi:bi + 1].float().expand(K, P, -1); pv_r = pv_b[bi:bi + 1].expand(K, P)
            with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=AMP):
                scc, _ = head(hp_r, pv_r, ha_f, av, torch.from_numpy(pf_np).to(DEV), torch.from_numpy(pp_np).to(DEV), cphys, ms_t[:, 0])
            sc += float(wq[bi]) * scc.float().cpu().numpy()
        out[mid] = {s: (float(sc[i]) if vg[i] else None) for i, s in enumerate(cs)}
    del gnet, gck, head, cpck
    torch.cuda.empty_cache() if DEV == "cuda" else None
    return out


@torch.inference_mode()
def score_v11(lists, qrows, C):
    ck = torch.load(CK["v11"], map_location=DEV, weights_only=False)
    net = _v11k.V11MultiSpecIsomerCrossPhys(ck["cfg"]).to(DEV)
    net.load_state_dict(ck["state_dict"], strict=True); net.eval()
    out = {}
    for mid, cs in lists.items():
        rows = qrows.get(mid, [])[:32]
        if not rows or len(cs) < 2:
            continue
        aids, pols, ces, ceks, precs, mzs, its = [], [], [], [], [], [], []
        for r in rows:
            try:
                prec = float(r.precursor_mz)
                if not np.isfinite(prec) or prec <= 0:
                    continue
                mz = _v6k.array_value(r.ms2_mzs).astype(np.float64)
                it = _v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)
                if len(mz) != len(it) or len(mz) < 2:
                    continue
                ad = str(getattr(r, "adduct", "") or "")
                aid = _v6k.adduct_to_index(ad)
                pol_i = 1 if _v6k.parse_pol(getattr(r, "ionization_mode", ""), ad) >= 0.0 else -1
                cev, cek = _v6k.parse_ce(getattr(r, "collision_energy_ev", None))
                aids.append(aid); pols.append(pol_i); ces.append(cev); ceks.append(cek)
                precs.append(prec); mzs.append(mz); its.append(it)
            except Exception:
                continue
        gs, vg = C.graphs(cs)
        if not aids or sum(vg) < 2:
            continue
        K = len(cs)
        sel = _v11k.select_diverse_spectra_indices(aids, pols, ces, [1] * len(aids), max_specs=4, rng=None)
        sps = [(mzs[i], its[i], precs[i], aids[i], pols[i], ces[i], ceks[i], 1.0) for i in sel]
        pk = _v11k.pack_multi_spectra_peaks(sps, max_specs=4, peaks_per_spec=32, obs_min_rel=0.002)
        mpl = max(int(pk["pk_valid"].sum()), 1)
        sb = {k: torch.from_numpy(v[:mpl]).unsqueeze(0).to(DEV) for k, v in pk.items()}
        gb = _v6k.collate_graphs(gs, torch.device(DEV))
        frags = []
        for s in cs:
            fi = C.f.get(s)
            if fi is not None and len(fi["mass"]) > 191:
                if s not in C.f191:
                    C.f191[s] = _mk.enumerate_cleavage_v2(str(s), max_frags_out=191, return_masks=True)
                fi = C.f191[s]
            frags.append(_v11k.build_v11_frag_arrays(fi, max_atoms=96, max_frags=192))
        mf = max(max(f[4] for f in frags), 1)
        mr = torch.zeros((K, mf, 96), dtype=torch.float32, device=DEV)
        fm = torch.zeros((K, mf), dtype=torch.float32, device=DEV)
        fc = torch.zeros((K, mf), dtype=torch.float32, device=DEV)
        fd = torch.zeros((K, mf), dtype=torch.uint8, device=DEV)
        fv = torch.zeros((K, mf), dtype=torch.bool, device=DEV)
        for ci, (a, b, c, d, fn) in enumerate(frags):
            if fn > 0:
                mr[ci, :fn] = torch.from_numpy(a).to(DEV); fm[ci, :fn] = torch.from_numpy(b).to(DEV)
                fc[ci, :fn] = torch.from_numpy(c).to(DEV); fd[ci, :fn] = torch.from_numpy(d).to(DEV)
                fv[ci, :fn] = True
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=AMP):
            lg, _, _ = net.forward_slates(sb, gb, mr, fm, fc, fd, fv, K=K, edge_drop=0.0)
        sc = lg[0].float().cpu().numpy()
        out[mid] = {s: (float(sc[i]) if vg[i] and math.isfinite(float(sc[i])) else None) for i, s in enumerate(cs)}
    del net, ck
    torch.cuda.empty_cache() if DEV == "cuda" else None
    return out


@torch.inference_mode()
def v7g_retrieval(lists, qrows, C, chunk=64):
    """CV V7-G_XINST retrieval scores (build_cv_v7g_top25_cache.py: s_glob/temp + maxsim, quality-attention mean)."""
    ck = torch.load(CK["v7g"], map_location=DEV, weights_only=True)
    net = _v7k.V7GraphXInst(ck["cfg"]).to(DEV); net.load_state_dict(ck["state_dict"], strict=True); net.eval()
    temp = float(ck["cfg"]["temperature"])
    out = {}
    for mid, cs in lists.items():
        xs, ls, ms, ads = [], [], [], []
        for r in qrows.get(mid, []):
            prec = float(r.precursor_mz)
            mz = _v6k.array_value(r.ms2_mzs).astype(np.float64)
            it = _v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)
            if not np.isfinite(prec) or prec <= 0 or len(mz) != len(it) or len(mz) < 3:
                continue
            ad = str(r.adduct or "")
            x, n = _v6k.build_peak_tensor_v4(mz, it, prec, max_peaks=96)
            cev, cek = _v6k.parse_ce(r.collision_energy_ev)
            xs.append(x); ls.append(n); ads.append(_v6k.adduct_to_index(ad))
            ms.append(_v6k.build_meta_v4(prec, cev, cek, _v6k.parse_pol(r.ionization_mode, ad)))
        gs, vg = C.graphs(cs)
        if not xs:
            continue
        bx = (torch.from_numpy(np.stack(xs)).to(DEV), torch.tensor(ls, device=DEV), torch.from_numpy(np.stack(ms)).to(DEV),
              torch.tensor(ads, device=DEV))
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=AMP):
            z_s, p_tok, p_w, p_v, _, _, q_s = net.encode_spectra_with_quality(*bx)
        ns = len(xs)
        cols = []
        for c0 in range(0, len(cs), chunk):
            gb = _v6k.collate_graphs(gs[c0:c0 + chunk], torch.device(DEV))
            with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=AMP):
                g_mol, h_tok, a_w, a_m = net.encode_graphs(gb, edge_drop=0.0)
                s_ms = net.maxsim_pair_scores(p_tok, p_w, p_v, h_tok.unsqueeze(0).expand(ns, -1, -1, -1),
                                              a_w.unsqueeze(0).expand(ns, -1, -1), a_m.unsqueeze(0).expand(ns, -1, -1))
            cols.append(((z_s.float() @ g_mol.float().T) / temp + s_ms.float()).cpu().numpy())
        sc_mat = np.concatenate(cols, axis=1)
        q = q_s.float().cpu().numpy(); w = np.exp(q - q.max()); w /= max(float(w.sum()), 1e-12)
        sc = (w[:, None] * sc_mat).sum(0)
        out[mid] = {s: (float(sc[i]) if vg[i] else None) for i, s in enumerate(cs)}
    del net, ck
    torch.cuda.empty_cache() if DEV == "cuda" else None
    return out
