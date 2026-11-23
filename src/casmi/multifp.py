"""Multi-fingerprint structure target (FPNet-style): Morgan r2 + Morgan r3 + RDKit path + MACCS.

`full_bits` returns the raw concatenation (N_RAW bits); a model target uses a frequency-selected
subset of those columns (`select_bits`, indices saved next to the training data).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

BLOCKS = (("morgan2", 4096), ("morgan3", 4096), ("rdkit6", 2048), ("maccs", 167))
N_RAW = sum(size for _, size in BLOCKS)


def _chunk_bits(smiles: list[str]) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gens = (
        rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096),
        rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096),
        rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=6, fpSize=2048),
    )
    out = np.zeros((len(smiles), N_RAW), dtype=np.uint8)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is None:
            continue
        parts = [g.GetFingerprintAsNumPy(mol) for g in gens]
        parts.append(np.frombuffer(MACCSkeys.GenMACCSKeys(mol).ToBitString().encode(), dtype=np.uint8) - ord("0"))
        out[i] = np.concatenate(parts)
    return out


def full_bits(smiles: list[str], n_jobs: int = 1, chunk: int = 20000) -> np.ndarray:
    """(n, N_RAW) uint8 bit matrix; an all-zero row where RDKit cannot parse the SMILES."""
    smiles = list(smiles)
    if n_jobs <= 1 or len(smiles) <= chunk:
        return _chunk_bits(smiles)
    parts = [smiles[i : i + chunk] for i in range(0, len(smiles), chunk)]
    with ProcessPoolExecutor(n_jobs) as ex:
        return np.concatenate(list(ex.map(_chunk_bits, parts)))


def select_bits(bits: np.ndarray, min_freq: float, max_freq: float) -> np.ndarray:
    """Column indices whose on-frequency over the rows lies in [min_freq, max_freq]."""
    if not 0.0 <= min_freq <= max_freq <= 1.0:
        raise ValueError(f"need 0 <= min_freq <= max_freq <= 1, got {min_freq}, {max_freq}")
    freq = bits.mean(axis=0)
    return np.flatnonzero((freq >= min_freq) & (freq <= max_freq))


def _chunk_selected(smiles: list[str], idx: np.ndarray) -> np.ndarray:
    return np.packbits(_chunk_bits(smiles)[:, idx], axis=1)


def selected_packed(smiles: list[str], idx: np.ndarray, n_jobs: int = 1, chunk: int = 20000) -> np.ndarray:
    """Packed bits of the selected columns `idx`, computed per worker chunk (low peak memory)."""
    from functools import partial

    smiles = list(smiles)
    if n_jobs <= 1 or len(smiles) <= chunk:
        return _chunk_selected(smiles, idx)
    parts = [smiles[i : i + chunk] for i in range(0, len(smiles), chunk)]
    with ProcessPoolExecutor(n_jobs) as ex:
        return np.concatenate(list(ex.map(partial(_chunk_selected, idx=idx), parts)))
