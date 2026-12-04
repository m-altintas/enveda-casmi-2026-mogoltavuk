"""Overlay of our spectrum models on an external answer list (e.g. the public 0.514 stack).

Each molecule's top-N list is split into same-formula groups; every group keeps its slots and is
re-ordered by z(base) + w * z(ours), where base = 1 / (position + 1) and `ours` is the sum of the
within-group z-scores of our model scores. Groups with one member, or with any missing score, keep
their order. The list beyond N is untouched.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("overlay")


def _z(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-12 else np.zeros_like(x)


def reorder_groups(formulas: list[str], scores: np.ndarray, w: float, lock_first: bool = False) -> list[int]:
    """New order (indices into the top-N list) after the same-formula reorder.

    formulas: formula per position ('' = unknown, never grouped); scores: (n, k) our model scores,
    NaN where missing. lock_first keeps position 0 fixed (its group re-orders the remaining slots).
    """
    n = len(formulas)
    order = list(range(n))
    base = 1.0 / (np.arange(n) + 1.0)
    groups: dict[str, list[int]] = {}
    for i, f in enumerate(formulas):
        if f and not (lock_first and i == 0):
            groups.setdefault(f, []).append(i)
    for slots in groups.values():
        if len(slots) < 2:
            continue
        s = scores[slots]
        if not np.isfinite(s).all():
            continue
        ours = np.sum([_z(s[:, j]) for j in range(s.shape[1])], axis=0)
        key = _z(base[slots]) + w * _z(ours)
        ranked = [slots[j] for j in np.argsort(-key, kind="stable")]
        for slot, src in zip(slots, ranked):
            order[slot] = src
    return order


def formula(smiles: str) -> str:
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    m = Chem.MolFromSmiles(smiles)
    return rdMolDescriptors.CalcMolFormula(m) if m is not None else ""


def model_scores(t: pd.DataFrame, test_path: Path, code: Path, fp_file: str, fpnet_files: list[str]) -> np.ndarray:
    """(len(t), 2) array: mfp dual-head embedding score `emb` and FPNet bank score `emb2` per candidate row.

    t has columns molecule_id, smiles. Mirrors spectral_scores / fpnet_scores of the probe kernel.
    """
    import torch

    from casmi.abo import fpnet
    from casmi.abo.fingerprints import selected_packed as abo_packed
    from casmi.abo.inference import molecule_logits, read_spectra
    from casmi.chem import neutral_mass
    from casmi.contrastive import embed_structures, load_dual, molecule_outputs
    from casmi.fpmodel import adduct_index, featurize
    from casmi.multifp import selected_packed as mfp_packed
    from casmi.peak_io import iter_top_k

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_jobs = os.cpu_count() or 1
    out = np.full((len(t), 2), np.nan, np.float32)
    groups = t.groupby("molecule_id", sort=False).indices
    smiles = t["smiles"].fillna("").tolist()

    test = pd.read_parquet(test_path, columns=["molecule_id", "adduct", "precursor_mz"])
    peaks = list(iter_top_k(test_path))
    q_mz, q_int = np.stack([p[0] for p in peaks]), np.stack([p[1] for p in peaks])
    adducts = test["adduct"].astype(str).to_numpy()
    prec = test["precursor_mz"].to_numpy(np.float64)
    mass = np.array([neutral_mass(p, a) for p, a in zip(prec, adducts)], np.float32)
    model, senc = load_dual(code / fp_file, dev)
    arrays = (q_mz, q_int, prec.astype(np.float32), adduct_index(adducts), mass)
    x = featurize(*(torch.from_numpy(np.ascontiguousarray(a)).to(dev) for a in arrays))
    mols, p, e = molecule_outputs(model, test["molecule_id"].to_numpy(), x)
    embs = pd.DataFrame(e, index=mols)
    n_bits = p.shape[1]  # the padded packbits width the model was trained on (as in the probe kernel)
    packed = mfp_packed(smiles, np.load(code / "mfp_bits.npy"), n_jobs=n_jobs)
    for mol, idx in groups.items():
        if mol in embs.index:
            bits = np.unpackbits(packed[idx], axis=1)[:, :n_bits]
            out[idx, 0] = embed_structures(senc, bits, dev) @ embs.loc[mol].to_numpy(np.float32)
    del model, senc

    bank = fpnet.ModelBank([str(code / f) for f in fpnet_files], str(dev))
    ids = test["molecule_id"].to_numpy()
    z = molecule_logits(bank, read_spectra(test_path), {m: np.flatnonzero(ids == m) for m in np.unique(ids)})
    packed2 = abo_packed(smiles, np.load(code / "fp_bits.npy"), n_jobs=n_jobs)
    for mol, idx in groups.items():
        if mol in z:
            bits = np.unpackbits(packed2[idx], axis=1)[:, : bank.nbits].astype(np.float32)
            out[idx, 1] = bits @ z[mol].astype(np.float32)
    return out


def apply(sub: pd.DataFrame, scores: np.ndarray, t: pd.DataFrame, w: float, top_n: int = 25,
          lock_first: bool = False) -> tuple[pd.DataFrame, dict]:
    """Re-ordered copy of `sub` (molecule_id, smiles ';'-joined) and an audit dict."""
    rows = t.groupby("molecule_id", sort=False).indices
    new, moved, moved1, regrouped = [], 0, 0, 0
    for mid, raw in zip(sub["molecule_id"], sub["smiles"]):
        cands = [s for s in str(raw).split(";") if s]
        idx = rows.get(mid)
        if idx is None or len(cands) < 2:
            new.append(raw)
            continue
        top = cands[:top_n]
        sel = idx[np.argsort(t["pos"].to_numpy()[idx])]
        order = reorder_groups(t["formula"].to_numpy()[sel].tolist(), scores[sel], w, lock_first)
        re = [top[i] for i in order] + cands[top_n:]
        moved += re != cands
        moved1 += re[0] != cands[0]
        regrouped += order != list(range(len(order)))
        new.append(";".join(re))
    out = sub.assign(smiles=new)
    return out, dict(molecules=len(sub), changed=int(moved), rank1_changed=int(moved1), w=w, lock_first=lock_first)
