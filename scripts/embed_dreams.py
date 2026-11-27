"""DreaMS embeddings for peak arrays written by eval_dreams_analogs.py prep (casmi-2026-dreams env).

Usage: python scripts/embed_dreams.py <in.npz> <out.npy> [--batch 256]
"""

import argparse

import numpy as np
import torch
from dreams.api import PreTrainedModel
from dreams.definitions import DREAMS_EMBEDDING
from dreams.utils import data as du
from dreams.utils import dformats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    d = np.load(a.inp)
    mz, it, prec = d["mz"], d["it"], d["prec"]
    pm = PreTrainedModel.from_name(DREAMS_EMBEDDING)
    model = pm.model
    pre = du.SpectrumPreprocessor(dformat=dformats.DataFormatA(), n_highest_peaks=pm.n_highest_peaks)
    out = np.zeros((len(mz), 1024), np.float16)
    for s in range(0, len(mz), a.batch):
        specs = []
        for i in range(s, min(s + a.batch, len(mz))):
            keep = it[i] > 0
            spec = np.stack([mz[i][keep], it[i][keep]]).astype(np.float64)
            specs.append(pre(spec, prec_mz=float(prec[i]), high_form=False))
        x = torch.from_numpy(np.stack(specs)).to(device=model.device, dtype=model.dtype)
        with torch.inference_mode():
            out[s:s + len(specs)] = model(x).float().cpu().numpy()
        if (s // a.batch) % 100 == 0:
            print(f"{s + len(specs)}/{len(mz)}", flush=True)
    np.save(a.out, out)


if __name__ == "__main__":
    main()
