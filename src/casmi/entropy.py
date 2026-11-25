"""Spectral entropy similarity over the reference library (Flash entropy search, `ms_entropy`).

Entropy similarity (Li et al. 2021) weights low-entropy spectra's intensities up and is more
robust than cosine for library matching. Two variants per reference spectrum:

- `open`: plain entropy similarity, fragments matched by m/z at any precursor mass;
- `hybrid`: fragments may match directly or as neutral losses from the precursor, so an analog
  differing by a substituent (shifted precursor and the fragments that keep it) still scores high.

Flash indices hold the whole library in RAM (~7 GB per 1M spectra while building), so the
library is split into chunks of `chunk` spectra, each its own index. `search` returns dense
arrays in the caller's row order: one score per reference row, 0 for rows emptied by cleaning
(peaks above precursor - 1.6 Da and below 1% of the base peak are removed, the package default).
Scenario exclusions are applied by the caller, by masking rows of the dense result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from ms_entropy import FlashEntropySearch

METHODS = ("open", "hybrid")
MS2_TOL = 0.02  # Da; timsTOF and library spectra alike
DEFAULT_CHUNK = 400_000


def padded_to_peaks(mz: np.ndarray, intensity: np.ndarray) -> np.ndarray:
    """One zero-padded top-k row -> (n, 2) float32 peaks without padding."""
    keep = np.asarray(intensity) > 0
    return np.stack([np.asarray(mz)[keep], np.asarray(intensity)[keep]], 1).astype(np.float32)


def top_rows(scores: np.ndarray, allowed: np.ndarray, k: int) -> np.ndarray:
    """Positions of the k highest positive scores among `allowed` positions, best first."""
    s = np.where(allowed, scores, 0.0)
    kk = min(k, len(s))
    part = np.argpartition(-s, kk - 1)[:kk] if kk else np.array([], dtype=np.int64)
    part = part[s[part] > 0]
    return part[np.argsort(-s[part], kind="stable")]


def search_records(idx: "EntropyIndex", lib_rows: np.ndarray, lib_mass: np.ndarray, q_rows: np.ndarray,
                   q_prec: np.ndarray, q_mz: np.ndarray, q_int: np.ndarray, q_mass: np.ndarray,
                   win_mask: np.ndarray, analog_masks: dict[str, np.ndarray], k: int, ppm: float,
                   lib_keys: np.ndarray | None = None, q_keys: np.ndarray | None = None) -> pd.DataFrame:
    """Search each query and keep, as (q_row, ref_row, kind, open, hybrid) records:
    `win` = allowed rows (win_mask) whose structure mass is within `ppm` of the query molecule's mass
    (q_mass, NaN = none); one kind per analog mask = its k best rows by open and by hybrid. With
    lib_keys/q_keys, analog rows of the query's own structure are skipped (CV; the window holds them).
    q_rows label the queries; lib_rows label idx's rows (the index was built over them, in order)."""
    out = []
    for n, q in enumerate(q_rows):
        s = idx.search(q_prec[n], q_mz[n], q_int[n])
        mass = q_mass[n]
        win = (np.flatnonzero(win_mask & (np.abs(lib_mass - mass) <= mass * ppm * 1e-6))
               if np.isfinite(mass) else np.zeros(0, dtype=np.int64))
        groups = [("win", win)]
        other = (lib_keys != q_keys[n]) if q_keys is not None else True
        for kind, ok in analog_masks.items():
            groups.append((kind, np.union1d(top_rows(s["open"], ok & other, k), top_rows(s["hybrid"], ok & other, k))))
        for kind, rows in groups:
            out.append(pd.DataFrame({"q_row": np.int32(q), "ref_row": lib_rows[rows].astype(np.int32), "kind": kind,
                                     "open": s["open"][rows], "hybrid": s["hybrid"][rows]}))
    cols = {"q_row": np.int32, "ref_row": np.int32, "kind": str, "open": np.float32, "hybrid": np.float32}
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame({c: pd.Series(dtype=t) for c, t in cols.items()})


class EntropyIndex:
    """Flash entropy indices over padded (n, k) peak arrays with per-row precursor m/z."""

    def __init__(self, mz: np.ndarray, intensity: np.ndarray, precursor_mz: np.ndarray,
                 chunk: int = DEFAULT_CHUNK) -> None:
        self.n = len(mz)
        self._parts: list[tuple[FlashEntropySearch, np.ndarray]] = []
        for s in range(0, self.n, chunk):
            spectra = [{"precursor_mz": float(precursor_mz[r]), "peaks": padded_to_peaks(mz[r], intensity[r]), "row": r}
                       for r in range(s, min(s + chunk, self.n))]
            es = FlashEntropySearch(max_ms2_tolerance_in_da=MS2_TOL * 1.2)
            kept = es.build_index(spectra)
            rows = np.fromiter((sp["row"] for sp in kept), dtype=np.int64, count=len(kept))
            self._parts.append((es, rows))

    def search(self, precursor_mz: float, mz: np.ndarray, intensity: np.ndarray) -> dict[str, np.ndarray]:
        """Dense open and hybrid similarities of one padded query row to every reference row."""
        out = {m: np.zeros(self.n, dtype=np.float32) for m in METHODS}
        peaks = padded_to_peaks(mz, intensity)
        if len(peaks) == 0:
            return out
        for es, rows in self._parts:
            clean = es.clean_spectrum_for_search(float(precursor_mz), peaks)
            if len(clean) == 0:
                return out
            res = es.search(float(precursor_mz), clean, method=list(METHODS), ms2_tolerance_in_da=MS2_TOL)
            for m in METHODS:
                out[m][rows] = res[f"{m}_search"]
        return out
