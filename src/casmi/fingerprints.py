"""Structure fingerprints (Morgan, radius 2) and similarity to a predicted fingerprint."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

N_BITS = 2048
RADIUS = 2


def _chunk_bits(smiles: list[str]) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=N_BITS)
    out = np.zeros((len(smiles), N_BITS), dtype=np.uint8)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is not None:
            out[i] = gen.GetFingerprintAsNumPy(mol)
    return out


def morgan_bits(smiles: list[str], n_jobs: int = 1, chunk: int = 20000) -> np.ndarray:
    """(n, N_BITS) uint8 bit matrix; an all-zero row where RDKit cannot parse the SMILES."""
    smiles = list(smiles)
    if n_jobs <= 1 or len(smiles) <= chunk:
        return _chunk_bits(smiles)
    parts = [smiles[i : i + chunk] for i in range(0, len(smiles), chunk)]
    with ProcessPoolExecutor(n_jobs) as ex:
        return np.concatenate(list(ex.map(_chunk_bits, parts)))


def _chunk_packed(smiles: list[str]) -> np.ndarray:
    return np.packbits(_chunk_bits(smiles), axis=1)


def morgan_packed(smiles: list[str], n_jobs: int = 1, chunk: int = 20000) -> np.ndarray:
    """Like morgan_bits but packed (np.packbits) inside each worker: 8x less peak memory."""
    smiles = list(smiles)
    if n_jobs <= 1 or len(smiles) <= chunk:
        return _chunk_packed(smiles)
    parts = [smiles[i : i + chunk] for i in range(0, len(smiles), chunk)]
    with ProcessPoolExecutor(n_jobs) as ex:
        return np.concatenate(list(ex.map(_chunk_packed, parts)))


def tanimoto_to_probs(probs: np.ndarray, fps: np.ndarray) -> np.ndarray:
    """Continuous Tanimoto between a predicted bit-probability vector and candidate bit rows."""
    fps = fps.astype(np.float32)
    inter = fps @ probs
    union = probs.sum() + fps.sum(axis=1) - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
