"""Packed FPNet target fingerprints (casmi.abo.chem.raw_fingerprint columns `bits`) for candidate SMILES."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from . import chem


def _chunk(smiles: list[str], bits: np.ndarray) -> np.ndarray:
    out = np.zeros((len(smiles), (len(bits) + 7) // 8), np.uint8)
    for i, s in enumerate(smiles):
        fp = chem.raw_fingerprint(s) if s else None
        if fp is not None:
            out[i] = np.packbits(fp[bits])
    return out


def selected_packed(smiles: list[str], bits: np.ndarray, n_jobs: int = 1, chunk: int = 20000) -> np.ndarray:
    """(n, ceil(len(bits)/8)) uint8; unparsable SMILES give an all-zero row."""
    smiles = list(smiles)
    if n_jobs <= 1 or len(smiles) <= chunk:
        return _chunk(smiles, bits)
    parts = [smiles[i : i + chunk] for i in range(0, len(smiles), chunk)]
    with ProcessPoolExecutor(n_jobs) as ex:
        return np.concatenate(list(ex.map(partial(_chunk, bits=bits), parts)))
