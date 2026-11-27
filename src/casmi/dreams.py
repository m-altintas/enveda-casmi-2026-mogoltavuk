"""DreaMS spectrum embeddings from the TorchScript release (numpy and torch only).

Reproduces dreams.utils.data.SpectrumPreprocessor (data format A, 100 highest peaks, intensities
relative to the base peak, precursor peak (prec_mz, 1.1) prepended) on fixed-width peak arrays.
Model file: huggingface.co/roman-bushuiev/DreaMS, DreaMS_embedding_model_torchscript.pt (embedding
fine-tune on MoNA, no NIST20 in training: Bushuiev et al., Nat. Biotechnol. 2025, Methods).
Positive mode only (format A takes charge +1). Spectra without peaks give NaN rows, as with the
dreams package.
"""

from __future__ import annotations

import numpy as np

N_PEAKS = 100
PREC_INTENS = 1.1
DIM = 1024


def preprocess(mz: np.ndarray, it: np.ndarray, prec: np.ndarray) -> np.ndarray:
    """(n, N_PEAKS + 1, 2) float32 model input from padded peak arrays (zero intensity = padding)."""
    n, w = mz.shape
    if w > N_PEAKS:
        raise ValueError(f"{w} peaks per row; trimming to {N_PEAKS} is not implemented")
    order = np.argsort(it <= 0, axis=1, kind="stable")  # real peaks first, original order kept
    real = np.take_along_axis(it > 0, order, 1)
    mz_c = np.where(real, np.take_along_axis(mz, order, 1), 0.0)
    it_c = np.where(real, np.take_along_axis(it, order, 1), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        it_c = it_c / it_c.max(1, keepdims=True)
    x = np.zeros((n, N_PEAKS + 1, 2), np.float32)
    x[:, 0, 0] = prec
    x[:, 0, 1] = PREC_INTENS
    x[:, 1:w + 1, 0] = mz_c
    x[:, 1:w + 1, 1] = it_c
    return x


def load_model(path, device: str):
    import torch

    model = torch.jit.load(str(path), map_location=device).eval()
    for mod in model.modules():  # the release was traced on CPU and stores its device as an attribute
        if hasattr(mod, "_device"):
            mod._device = torch.device(device)
    return model


def embed(model, mz: np.ndarray, it: np.ndarray, prec: np.ndarray, device: str, batch: int = 256,
          log_every: int = 0) -> np.ndarray:
    """(n, DIM) float16 embeddings."""
    import torch

    out = np.zeros((len(mz), DIM), np.float16)
    for s in range(0, len(mz), batch):
        e = min(s + batch, len(mz))
        x = torch.from_numpy(preprocess(mz[s:e], it[s:e], prec[s:e])).to(device)
        with torch.inference_mode():
            out[s:e] = model(x).float().cpu().numpy()
        if log_every and (s // batch) % log_every == 0:
            print(f"{e}/{len(mz)}", flush=True)
    return out
