"""Peak-set transformer: a spectrum encoder that keeps the exact m/z of every peak.

The MLP models (casmi.fpmodel, casmi.contrastive) bin peaks at 1 Da, which throws away the mass
defect, the main clue to elemental composition. Here each of the (up to 64) peaks is a token
built from Fourier features of its exact m/z and of its neutral loss from the precursor, plus its
intensity. A precursor token carries the neutral mass and adduct. A small transformer encoder
mixes the tokens; the precursor token output feeds the same two heads as DualHeadMLP
(fingerprint logits and a unit-norm embedding), so the training loop, losses and structure
encoder are shared.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from casmi.fingerprints import N_BITS
from casmi.fpmodel import ADDUCTS

# wavelengths in Da: 0.01 resolves mass defect (float32 m/z carries ~1e-4 Da at 1,000 Da)
MIN_WAVELENGTH = 0.01
MAX_WAVELENGTH = 2000.0


def fourier(x: torch.Tensor, n_freq: int) -> torch.Tensor:
    """(...,) float32 masses -> (..., 2 * n_freq) sin/cos features over log-spaced wavelengths."""
    lam = torch.logspace(math.log10(MIN_WAVELENGTH), math.log10(MAX_WAVELENGTH), n_freq,
                         device=x.device, dtype=torch.float32)
    ang = 2 * math.pi * x.float()[..., None] / lam
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class PeakTransformer(nn.Module):
    """Spectrum -> (fingerprint logits, unit-norm embedding), same outputs as DualHeadMLP."""

    def __init__(self, d_model: int = 256, layers: int = 4, heads: int = 8, n_freq: int = 32, dim: int = 256,
                 dropout: float = 0.1, n_bits: int = N_BITS) -> None:
        super().__init__()
        self.n_freq = n_freq
        self.peak_in = nn.Linear(4 * n_freq + 2, d_model)
        self.prec_in = nn.Linear(2 * n_freq + 1, d_model)
        self.adduct = nn.Embedding(len(ADDUCTS) + 1, d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.fp_head = nn.Linear(d_model, n_bits)
        self.emb_head = nn.Linear(d_model, dim)

    def tokens(self, mz: torch.Tensor, it: torch.Tensor, precursor: torch.Tensor, adduct: torch.Tensor,
               mass: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Token embeddings (B, 1 + P, d) and padding mask (True = ignore)."""
        it = it.float().clamp(min=0)
        present = it > 0
        loss = (precursor[:, None].float() - mz.float()).clamp(min=0)
        peak = torch.cat([fourier(mz, self.n_freq), fourier(loss, self.n_freq),
                          torch.sqrt(it)[..., None], torch.log1p(100 * it)[..., None] / math.log(101)], dim=-1)
        m = torch.nan_to_num(mass.float(), nan=0.0)
        prec = torch.cat([fourier(m, self.n_freq), (m / 1000.0)[:, None]], dim=-1)
        tok = torch.cat([(self.prec_in(prec) + self.adduct(adduct))[:, None], self.peak_in(peak)], dim=1)
        pad = torch.cat([torch.zeros_like(present[:, :1]), ~present], dim=1)
        return tok, pad

    def forward(self, mz: torch.Tensor, it: torch.Tensor, precursor: torch.Tensor, adduct: torch.Tensor,
                mass: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tok, pad = self.tokens(mz, it, precursor, adduct, mass)
        h = self.norm(self.encoder(tok, src_key_padding_mask=pad)[:, 0])
        return self.fp_head(h), F.normalize(self.emb_head(h).float(), dim=1)


def load_peakformer(path, device: torch.device):
    """(PeakTransformer, StructureEncoder) from a train_contrastive.py --arch transformer checkpoint."""
    from casmi.contrastive import StructureEncoder

    ckpt = torch.load(path, map_location=device)
    model = PeakTransformer(**ckpt["arch_kwargs"]).to(device).eval()
    model.load_state_dict(ckpt["state"])
    senc = StructureEncoder(n_bits=ckpt.get("n_bits", N_BITS), dim=ckpt["dim"]).to(device).eval()
    senc.load_state_dict(ckpt["struct_state"])
    return model, senc
