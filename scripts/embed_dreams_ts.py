"""DreaMS embeddings with the TorchScript release, needing only numpy and torch.

Reproduces dreams.utils.data.SpectrumPreprocessor (data format A, 100 highest peaks, intensities
relative to the base peak, precursor peak (prec_mz, 1.1) prepended) on our fixed-width peak arrays,
so it runs where the dreams package cannot be installed (RunPod, the Kaggle kernel). Model file:
huggingface.co/roman-bushuiev/DreaMS, DreaMS_embedding_model_torchscript.pt.

Input npz: mz, it (n, n_peaks; zero intensity = padding) and prec (n,). Output: (n, 1024) float16.
Spectra without peaks get NaN rows, as with the dreams package.
"""

import argparse
import time

import numpy as np
import torch

N_PEAKS = 100
PREC_INTENS = 1.1


def preprocess(mz: np.ndarray, it: np.ndarray, prec: np.ndarray) -> np.ndarray:
    """(n, N_PEAKS + 1, 2) float32 model input from padded peak arrays."""
    n, w = mz.shape
    if w > N_PEAKS:
        raise ValueError(f"{w} peaks per row; trimming to {N_PEAKS} is not implemented")
    order = np.argsort(it <= 0, axis=1, kind="stable")  # real peaks first, original order kept
    mz_c = np.take_along_axis(mz, order, 1)
    it_c = np.take_along_axis(it, order, 1)
    real = np.take_along_axis(it > 0, order, 1)
    mz_c = np.where(real, mz_c, 0.0)
    it_c = np.where(real, it_c, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        it_c = it_c / it_c.max(1, keepdims=True)
    x = np.zeros((n, N_PEAKS + 1, 2), np.float32)
    x[:, 0, 0] = prec
    x[:, 0, 1] = PREC_INTENS
    x[:, 1:w + 1, 0] = mz_c
    x[:, 1:w + 1, 1] = it_c
    return x


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--model", required=True, help="path to DreaMS_embedding_model_torchscript.pt")
    ap.add_argument("--batch", type=int, default=512)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.jit.load(a.model, map_location=dev).eval()
    for mod in model.modules():  # the release was traced on CPU and stores its device as an attribute
        if hasattr(mod, "_device"):
            mod._device = torch.device(dev)
    d = np.load(a.inp)
    mz, it, prec = d["mz"], d["it"], d["prec"]
    out = np.zeros((len(mz), 1024), np.float16)
    t0 = time.time()
    for s in range(0, len(mz), a.batch):
        e = min(s + a.batch, len(mz))
        x = torch.from_numpy(preprocess(mz[s:e], it[s:e], prec[s:e])).to(dev)
        with torch.inference_mode():
            out[s:e] = model(x).float().cpu().numpy()
        if (s // a.batch) % 200 == 0:
            print(f"{e}/{len(mz)} {time.time() - t0:.0f}s", flush=True)
    np.save(a.out, out)
    print(f"done {len(mz)} in {time.time() - t0:.0f}s, non-finite rows {(~np.isfinite(out).all(1)).sum()}", flush=True)


if __name__ == "__main__":
    main()
