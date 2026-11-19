"""Spectrum -> Morgan fingerprint predictor (a small MLP, MIST/MetFID-style baseline).

Input per spectrum: fragment intensities binned at 1 Da (0..FRAG_MAX), neutral losses from the
precursor binned at 1 Da (0..LOSS_MAX), adduct one-hot and neutral mass. Peaks come from the
(N, 64) top-k cache with the base peak scaled to 1; zero intensity marks padding.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from casmi.chem import ADDUCT_SHIFTS
from casmi.fingerprints import N_BITS

FRAG_MAX = 1000
LOSS_MAX = 500
ADDUCTS = tuple(ADDUCT_SHIFTS)
N_EXTRA = len(ADDUCTS) + 2  # adduct one-hot (+ unknown) and scaled neutral mass
N_FEATURES = FRAG_MAX + LOSS_MAX + N_EXTRA


def adduct_index(adducts) -> np.ndarray:
    """Index into ADDUCTS; len(ADDUCTS) for an adduct outside the table."""
    lookup = {a: i for i, a in enumerate(ADDUCTS)}
    return np.array([lookup.get(str(a), len(ADDUCTS)) for a in adducts], dtype=np.int64)


def featurize(
    mz: torch.Tensor, it: torch.Tensor, precursor: torch.Tensor, adduct: torch.Tensor, mass: torch.Tensor
) -> torch.Tensor:
    """(B, 64) peaks + per-row metadata -> (B, N_FEATURES) float tensor on the same device."""
    b = mz.shape[0]
    present = it > 0
    w = torch.sqrt(it.clamp(min=0))
    out = torch.zeros(b, N_FEATURES, device=mz.device)
    frag = torch.round(mz).long()
    ok = present & (frag >= 0) & (frag < FRAG_MAX)
    out[:, :FRAG_MAX].scatter_reduce_(1, frag.clamp(0, FRAG_MAX - 1), torch.where(ok, w, 0.0), "amax")
    loss = torch.round(precursor[:, None] - mz).long()
    ok = present & (loss >= 1) & (loss < LOSS_MAX)
    out[:, FRAG_MAX : FRAG_MAX + LOSS_MAX].scatter_reduce_(
        1, loss.clamp(0, LOSS_MAX - 1), torch.where(ok, w, 0.0), "amax"
    )
    base = FRAG_MAX + LOSS_MAX
    out[torch.arange(b, device=mz.device), base + adduct] = 1.0
    out[:, -1] = torch.nan_to_num(mass, nan=0.0) / 1000.0
    return out


class FingerprintMLP(nn.Module):
    def __init__(self, hidden: int = 2048, dropout: float = 0.3, n_bits: int = N_BITS) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_FEATURES, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_bits),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_model(path, device: torch.device) -> FingerprintMLP:
    ckpt = torch.load(path, map_location=device)
    model = FingerprintMLP(hidden=ckpt["hidden"]).to(device).eval()
    model.load_state_dict(ckpt["state"])
    return model


def molecule_probs(
    model: FingerprintMLP, ids: np.ndarray, mz: np.ndarray, it: np.ndarray, precursor: np.ndarray,
    adducts: np.ndarray, mass: np.ndarray, device: torch.device,
) -> "pd.DataFrame":
    """Fingerprint bit probabilities averaged over each molecule's spectra (index = molecule)."""
    import pandas as pd

    arrays = (mz, it, precursor.astype(np.float32), adduct_index(adducts), mass.astype(np.float32))
    with torch.no_grad():
        x = featurize(*(torch.from_numpy(np.ascontiguousarray(a)).to(device) for a in arrays))
        probs = torch.sigmoid(model(x).float()).cpu().numpy()
    return pd.DataFrame(probs, index=np.asarray(ids)).groupby(level=0).mean()
