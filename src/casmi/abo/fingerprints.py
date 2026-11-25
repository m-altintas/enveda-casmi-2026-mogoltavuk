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


def write_selected_packed(path, smiles: list[str], bits: np.ndarray, n_jobs: int = 1, chunk: int = 20000) -> int:
    """Like selected_packed, but streams chunks into an .npy memmap at `path`; returns the empty-row count."""
    smiles = list(smiles)
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(len(smiles), (len(bits) + 7) // 8))
    parts = [smiles[i : i + chunk] for i in range(0, len(smiles), chunk)]
    empty = 0
    with ProcessPoolExecutor(max(1, n_jobs)) as ex:
        for k, block in enumerate(ex.map(partial(_chunk, bits=bits), parts)):
            out[k * chunk : k * chunk + len(block)] = block
            empty += int((block.sum(1) == 0).sum())
    out.flush()
    del out
    return empty
