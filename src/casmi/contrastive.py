"""Contrastive spectrum <-> structure matching against same-mass decoys.

The ranking task is to pick the answer among isomers and near-isomers, so the training signal
is an InfoNCE loss where each spectrum must score its structure above structures of the same
mass (within `ppm`) and above the other structures in the batch. Structures are encoded from
their Morgan bits, so unseen PubChem candidates get embeddings at inference.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from casmi.fingerprints import N_BITS
from casmi.fpmodel import N_FEATURES


def isomer_windows(mass_sorted: np.ndarray, ppm: float) -> tuple[np.ndarray, np.ndarray]:
    """[lo, hi) index range of structures within `ppm` of each structure (masses sorted)."""
    m = np.asarray(mass_sorted, dtype=np.float64)
    if np.any(np.diff(m) < 0):
        raise ValueError("masses must be sorted")
    tol = m * ppm * 1e-6
    return np.searchsorted(m, m - tol, "left"), np.searchsorted(m, m + tol, "right")


def sample_decoys(lo: torch.Tensor, hi: torch.Tensor, pos: torch.Tensor, k: int,
                  generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """k random indices in [lo, hi) per row and a mask of those that differ from `pos`."""
    u = torch.rand(len(lo), k, generator=generator).to(lo.device)
    idx = lo[:, None] + (u * (hi - lo)[:, None].float()).long()
    idx = torch.minimum(idx, (hi - 1)[:, None])
    return idx, idx != pos[:, None]


def pick_negatives(ik14: np.ndarray, lsid: np.ndarray, exclude: set[str], k: int, top: int,
                   rng: np.random.Generator) -> np.ndarray:
    """Up to k window indices drawn without replacement from the `top` best-documented (by lsid)
    structures whose key is not in `exclude`."""
    ok = np.flatnonzero([key not in exclude for key in ik14]) if len(ik14) else np.array([], dtype=np.int64)
    if len(ok) == 0:
        return ok
    best = ok[np.argsort(-np.asarray(lsid, dtype=np.float64)[ok], kind="stable")[:top]]
    return rng.choice(best, size=min(k, len(best)), replace=False)


def info_nce(z_spec: torch.Tensor, z_pos: torch.Tensor, z_dec: torch.Tensor, dec_valid: torch.Tensor,
             temp: float, same: torch.Tensor | None = None) -> torch.Tensor:
    """InfoNCE over [own structure, in-batch structures, decoys]; unit-norm inputs.

    same: (B, B) mask of in-batch pairs that share a structure (they are not negatives).
    """
    batch = z_spec @ z_pos.T / temp
    if same is not None:
        batch = batch.masked_fill(same & ~torch.eye(len(batch), dtype=torch.bool, device=batch.device), -1e4)
    dec = torch.einsum("bd,bkd->bk", z_spec, z_dec) / temp
    dec = dec.masked_fill(~dec_valid, -1e4)
    logits = torch.cat([batch, dec], dim=1)
    return F.cross_entropy(logits, torch.arange(len(batch), device=batch.device))


class StructureEncoder(nn.Module):
    def __init__(self, n_bits: int = N_BITS, dim: int = 256, hidden: int = 1024) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_bits, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, bits: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(bits), dim=1)


class DualHeadMLP(nn.Module):
    """Spectrum MLP trunk with a fingerprint head (BCE) and an embedding head (contrastive)."""

    def __init__(self, hidden: int = 2048, dim: int = 256, dropout: float = 0.3, n_bits: int = N_BITS) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(N_FEATURES, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
        )
        self.fp_head = nn.Linear(hidden, n_bits)
        self.emb_head = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        return self.fp_head(h), F.normalize(self.emb_head(h), dim=1)


def load_dual(path, device: torch.device) -> tuple[nn.Module, StructureEncoder]:
    """(spectrum model, structure encoder); a PeakTransformer when the checkpoint says so."""
    ckpt = torch.load(path, map_location=device)
    if ckpt.get("arch") == "transformer":
        from casmi.peakformer import load_peakformer

        return load_peakformer(path, device)
    n_bits = ckpt.get("n_bits", N_BITS)  # older checkpoints: 2048-bit Morgan
    model = DualHeadMLP(hidden=ckpt["hidden"], dim=ckpt["dim"], n_bits=n_bits).to(device).eval()
    model.load_state_dict(ckpt["state"])
    senc = StructureEncoder(n_bits=n_bits, dim=ckpt["dim"]).to(device).eval()
    senc.load_state_dict(ckpt["struct_state"])
    return model, senc


@torch.no_grad()
def molecule_outputs(model: nn.Module, ids: np.ndarray, x, chunk: int = 8192):
    """Per-molecule mean fingerprint probabilities and unit mean embedding, rows sorted by id.

    x is the featurized tensor (DualHeadMLP) or a tuple of per-row tensors (PeakTransformer)."""
    xs = x if isinstance(x, tuple) else (x,)
    if isinstance(x, tuple):
        chunk = min(chunk, 1024)  # transformer activations must fit a 4 GB GPU
    probs, embs = [], []
    for s in range(0, len(xs[0]), chunk):
        logits, z = model(*(a[s:s + chunk] for a in xs))
        probs.append(torch.sigmoid(logits.float()).cpu())
        embs.append(z.float().cpu())
    uniq, inv = np.unique(np.asarray(ids), return_inverse=True)
    inv_t = torch.from_numpy(inv)
    p = torch.zeros(len(uniq), probs[0].shape[1]).index_add_(0, inv_t, torch.cat(probs))
    e = torch.zeros(len(uniq), embs[0].shape[1]).index_add_(0, inv_t, torch.cat(embs))
    counts = torch.bincount(inv_t, minlength=len(uniq)).float()[:, None]
    return uniq, (p / counts).numpy(), F.normalize(e, dim=1).numpy()


@torch.no_grad()
def embed_structures(senc: StructureEncoder, bits: np.ndarray, device: torch.device, chunk: int = 16384) -> np.ndarray:
    out = [senc(torch.from_numpy(bits[s:s + chunk]).float().to(device)).cpu() for s in range(0, len(bits), chunk)]
    return torch.cat(out).numpy() if out else np.zeros((0, senc.net[-1].out_features), dtype=np.float32)
