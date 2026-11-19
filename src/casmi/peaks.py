"""Peak preprocessing and binned cosine similarity.

Spectra are stored as fixed-width (k) float32 arrays, zero-padded, sorted by m/z. Similarity is
cosine over 0.01 Da bins of sqrt intensities: crude (a peak on a bin edge can split) but fully
vectorised, which is what a 2.5M-spectrum baseline needs.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

TOP_K = 64
BIN_WIDTH = 0.01
PRECURSOR_MARGIN = 2.0  # the test set drops peaks above precursor + 2 Da
N_BINS = int(2000 / BIN_WIDTH)


def top_k_peaks(
    mz: np.ndarray, intensity: np.ndarray, precursor_mz: float, k: int = TOP_K
) -> tuple[np.ndarray, np.ndarray]:
    """Keep the k strongest peaks at or below precursor + 2 Da, sorted by m/z, base peak = 1."""
    mz = np.asarray(mz, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)
    keep = (mz <= precursor_mz + PRECURSOR_MARGIN) & (intensity > 0)
    mz, intensity = mz[keep], intensity[keep]
    if len(mz) > k:
        idx = np.argpartition(-intensity, k - 1)[:k]
        mz, intensity = mz[idx], intensity[idx]
    order = np.argsort(mz)
    out_mz = np.zeros(k, dtype=np.float32)
    out_int = np.zeros(k, dtype=np.float32)
    out_mz[: len(mz)] = mz[order]
    if len(mz):
        out_int[: len(mz)] = intensity[order] / intensity.max()
    return out_mz, out_int


def binned_matrix(mz: np.ndarray, intensity: np.ndarray) -> sparse.csr_matrix:
    """(n, k) padded peaks -> L2-normalised sparse (n, N_BINS) of sqrt intensities."""
    n, k = mz.shape
    rows = np.repeat(np.arange(n), k)
    cols = np.clip((mz.ravel() / BIN_WIDTH).astype(np.int64), 0, N_BINS - 1)
    vals = np.sqrt(intensity.ravel().astype(np.float32))
    nonzero = vals > 0
    x = sparse.csr_matrix((vals[nonzero], (rows[nonzero], cols[nonzero])), shape=(n, N_BINS))
    x.sum_duplicates()
    norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return sparse.csr_matrix(sparse.diags(1.0 / norms) @ x)


def cosine_matrix(a: sparse.csr_matrix, b: sparse.csr_matrix) -> np.ndarray:
    """Dense (len(a), len(b)) cosine similarities of normalised rows."""
    return np.asarray((a @ b.T).todense(), dtype=np.float32)
