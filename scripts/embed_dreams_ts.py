"""DreaMS embeddings with the TorchScript release (casmi.dreams), needing only numpy and torch.

Input npz: mz, it (n, n_peaks; zero intensity = padding) and prec (n,). Output: (n, 1024) float16.
On a machine without the package installed, copy src/casmi/dreams.py next to this script.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).parent))
try:
    from casmi.dreams import embed, load_model
except ImportError:  # standalone copy on a pod
    from dreams_ts import embed, load_model  # type: ignore[no-redef]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--model", required=True, help="path to DreaMS_embedding_model_torchscript.pt")
    ap.add_argument("--batch", type=int, default=256, help="256 fits 24 GB; 1024 runs out of memory")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(a.inp)
    t0 = time.time()
    out = embed(load_model(a.model, dev), d["mz"], d["it"], d["prec"], dev, a.batch, log_every=200)
    np.save(a.out, out)
    print(f"done {len(out)} in {time.time() - t0:.0f}s, non-finite rows {(~np.isfinite(out).all(1)).sum()}", flush=True)


if __name__ == "__main__":
    main()
