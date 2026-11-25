"""FPNet molecule logits from raw spectra, shared by CV scoring and the Kaggle kernel.

Cleaning follows `casmi/build.py: build_spec_cache` of the public training code (precursor + 2 Da cut, 0.1%
floor, top 512, intensities to base peak 1), so test spectra reach the model exactly as the training spectra
did. Molecule logits follow `casmi/engine.py: model_logits`: z = 0.5 * (mean single-spectrum logits + mean
per-polarity merged-spectrum logits).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq
from numba import njit

from . import chem, fpnet
from .spectra import clean_peaks, merge_spectra

FLOOR, TOPK, OVER_PREC = 0.001, 512, 2.0


@njit(cache=True)
def clean_block(off_in, mz_in, it_in, prec, floor, topk, over):
    """casmi/build.py: clean_block (CSR peaks in, cleaned CSR peaks out)."""
    n = len(off_in) - 1
    out_off = np.zeros(n + 1, np.int64)
    mz_out = np.empty(len(mz_in), np.float32)
    it_out = np.empty(len(mz_in), np.float32)
    pos = 0
    for i in range(n):
        a = off_in[i]
        b = off_in[i + 1]
        m, v = clean_peaks(mz_in[a:b], it_in[a:b], prec[i], floor, topk, over)
        k = len(m)
        mz_out[pos : pos + k] = m
        it_out[pos : pos + k] = v
        pos += k
        out_off[i + 1] = pos
    return out_off, mz_out[:pos], it_out[:pos]


@dataclass(frozen=True)
class Spectra:
    """Cleaned CSR peaks plus the per-spectrum fields FPNet reads."""

    off: np.ndarray
    mz: np.ndarray
    it: np.ndarray
    prec: np.ndarray
    adduct: np.ndarray
    mode: np.ndarray
    ce: np.ndarray
    ce_n: np.ndarray

    def peaks(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(self.mz[self.off[i] : self.off[i + 1]]), np.asarray(self.it[self.off[i] : self.off[i + 1]])


def read_spectra(path) -> Spectra:
    """Clean every spectrum of a competition parquet (train or test layout), row order kept."""
    pf = pq.ParquetFile(path)
    cols = ["adduct", "ionization_mode", "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
    parts, total = [], 0
    for rg in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(rg, columns=cols)
        mzc = t.column("ms2_mzs").combine_chunks()
        itc = t.column("ms2_normalized_intensities").combine_chunks()
        off = mzc.offsets.to_numpy().astype(np.int64)
        mz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float64)
        it = itc.values.to_numpy(zero_copy_only=False).astype(np.float64)
        prec = t.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float64)
        o2, m2, i2 = clean_block(off, mz, it, prec, FLOOR, TOPK, OVER_PREC)
        ce = t.column("collision_energy_ev").to_pylist()
        parts.append(dict(
            off=o2[1:] + total, mz=m2, it=i2, prec=prec,
            adduct=np.array([chem.adduct_index(a) for a in t.column("adduct").to_pylist()], np.int64),
            mode=np.where(np.array(t.column("ionization_mode").to_pylist()) == "positive", 1, -1).astype(np.int64),
            ce=np.array([float(np.mean(x)) if x is not None and len(x) else np.nan for x in ce], np.float64),
            ce_n=np.array([len(x) if x is not None else 0 for x in ce], np.int64),
        ))
        total += len(m2)
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return Spectra(off=np.concatenate([[0], cat.pop("off")]).astype(np.int64), **cat)


def _item(mz, it, prec: float, adduct: int, ce: float, ce_known: bool, n_merged: int, mode: int) -> dict:
    pm, pi = fpnet.prep_peaks(mz, it, prec)
    return dict(mz=pm, it=pi, prec=float(prec), adduct_ix=int(adduct), ce=float(ce) if ce_known else 0.0,
                ce_known=1.0 if ce_known else 0.0, n_merged=min(max(1, int(n_merged)), 8), mode=float(mode))


def items(s: Spectra, rows: np.ndarray) -> tuple[list[dict], list[dict]]:
    """Single-spectrum items and one merged item per polarity for one molecule's spectra."""
    single = [_item(*s.peaks(i), s.prec[i], s.adduct[i], s.ce[i], not np.isnan(s.ce[i]), s.ce_n[i], s.mode[i])
              for i in rows]
    merged = []
    for md in (1, -1):
        grp = rows[s.mode[rows] == md]
        if len(grp) == 0:
            continue
        mm, ii = merge_spectra([s.peaks(i) for i in grp])
        ces = s.ce[grp][~np.isnan(s.ce[grp])]
        merged.append(_item(mm, ii, float(np.median(s.prec[grp])), np.bincount(s.adduct[grp]).argmax(),
                            ces.mean() if len(ces) else 0.0, len(ces) > 0, np.maximum(1, s.ce_n[grp]).sum(), md))
    return single, merged


def molecule_logits(bank: fpnet.ModelBank, s: Spectra, mol_rows: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = {}
    for mol, rows in mol_rows.items():
        single, merged = items(s, rows)
        out[mol] = 0.5 * (bank.logits(single).mean(0) + bank.logits(merged).mean(0))
    return out
