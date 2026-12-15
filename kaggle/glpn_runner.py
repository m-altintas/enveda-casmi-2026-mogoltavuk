"""GLACIER-PosNeg (GLPN) runner: casmi26-glacier's gl_runner.py with all adducts and the GLPN featurisation.

Installed as `gl_runner.py` in a staging copy of the casmi26-glacier package, next to the original renamed
`gl_runner_base.py`, so gl_fuse.run_gl drives it unchanged (same CLI, input JSON, out.json, budget, site). Pass the
fold checkpoint with `--ckpt`. Three things differ from the base runner, each matching
scripts/eval_glpn_vs_neural.py (the leak-free check, which follows hukumjailer's train_glacier_posneg.py):
  1. every spectrum whose adduct is in ADDUCT_MAP is scored (both polarities), under the mapped ms_pred adduct;
  2. query peaks: clean_target_peaks (max 128) -> prep_query; CE bucket 30 eV when unknown;
  3. prediction: model.forward(..., include_magma=False, is_decoy=True) -> _assemble_spec_frag -> post.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gl_runner_base as G  # noqa: E402

# = train_glacier_posneg.ADDUCT_MAP (hukumjailer), CASMI aliases -> ms_pred ion2onehot_pos keys
ADDUCT_MAP = {
    "[M-H]-": "[M-H]-", "[M+Cl]-": "[M+Cl]-", "[M-H2O-H]-": "[M-H2O-H]-", "[M-H-H2O]-": "[M-H2O-H]-",
    "[M+CHO2]-": "[M+CHO2]-", "[M+CH2O2-H]-": "[M+CHO2]-", "[M+FA-H]-": "[M+CHO2]-", "[M+HCOO]-": "[M+CHO2]-",
    "[M+Na]+": "[M+Na]+", "[M+K]+": "[M+K]+",
    "[M+H]+": "[M+H]+", "[M+NH4]+": "[M+NH4]+", "[M-H2O+H]+": "[M-H2O+H]+", "[M+H-H2O]+": "[M-H2O+H]+",
    "[M-2H2O+H]+": "[M-H4O2+H]+", "[M-H4O2+H]+": "[M-H4O2+H]+", "[M+H-2H2O]+": "[M-H4O2+H]+",
}


def clean_target_peaks(mz, it, prec, max_peaks=128):
    """= train_glacier_posneg.clean_target_peaks."""
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(it, dtype=np.float64)
    if len(mz) == 0:
        return None
    m = (mz > 0.0) & (mz <= prec + 2.0) & (it > 0.0)
    if not np.any(m):
        return None
    mz, it = mz[m], it[m]
    mx = float(it.max())
    if mx <= 0.0:
        return None
    it = it / mx
    keep = it >= 0.002
    mz, it = mz[keep], it[keep]
    if len(mz) < 3:
        return None
    if len(mz) > max_peaks:
        idx = np.argsort(-it)[:max_peaks]
        mz, it = mz[idx], it[idx]
    o = np.argsort(mz)
    return np.stack([mz[o], it[o]], axis=-1).astype(np.float32)


def molecule_plan(mol):
    """All mapped-adduct spectra -> list of (qm, qp, adduct, instr, ce_bucket)."""
    out = []
    for sp in mol.get("spectra") or []:
        ad = ADDUCT_MAP.get(str(sp.get("adduct") or "").strip())
        if ad is None:
            continue
        prec = float(sp["prec"])
        if not np.isfinite(prec) or prec <= 50.0:
            continue
        peaks = clean_target_peaks(sp["mz"], sp["it"], prec, max_peaks=128)
        if peaks is None:
            continue
        qm, qp = G.prep_query(peaks[:, 0].astype(np.float64), peaks[:, 1].astype(np.float64),
                              G.FLOOR, G.TOPK, G.POWER, G.ENTW)
        if not len(qm):
            continue
        ce = G.ce_bucket(G.spectrum_ce(sp))
        ce = 30.0 if not np.isfinite(ce) else ce
        out.append((qm, qp, ad, G.instr_token(sp), float(ce)))
    return out


def _run(self, keys):
    """= Predictor._run with the GLPN training-time forward (eval_glpn_vs_neural._glpn_predict)."""
    import torch
    outs = [None] * len(keys)
    items, idx = [], []
    for n, (c, ad, ins, ce) in enumerate(keys):
        try:
            items.append(self.fz.item(c, ad, float(ce), ins)); idx.append(n)
        except Exception as e:
            self.n_feat_fail += 1
            if self.n_feat_fail <= 5:
                self.log("featurise fail", c[:80], ad, repr(e)[:160])
    if items:
        b = G._batch_to_device(self.collate(items), self.dev)
        m = self.m
        with torch.no_grad():
            pred = m.forward(
                b["graphormer_input"], b["num_atoms"], b["adducts"], b["collision_engs"],
                root_form_vecs=b["root_form_vecs"], masses=b["masses"],
                adduct_mass_shifts=b["adduct_mass_shifts"], atom_form_vecs=b["atom_form_vecs"],
                adj_matrices=b["adj_matrices"], atom_hs=b["atom_hs"], total_hs=b["total_hs"],
                instruments=b["instruments"] if m.embed_instrument else None,
                include_magma=False, is_decoy=True)
            raw = m._assemble_spec_frag(pred, b["adduct_mass_shifts"])["spec"]
        for n, s in zip(idx, raw):
            outs[n] = G.post(s.float().cpu().numpy())
    return outs


G.molecule_plan = molecule_plan
G.Predictor._run = _run

if __name__ == "__main__":
    sys.exit(G.main())
