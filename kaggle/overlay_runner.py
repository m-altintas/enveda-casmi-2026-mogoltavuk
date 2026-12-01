"""Subprocess entry for the overlay cell: argv = code_dir test.parquet submission.csv out.csv w lock1."""

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import overlay  # written next to this file by the cell (src/casmi/overlay.py)

TOP_N = 25
FP_FILE = "fpdual_mfp_e4.pt"
FPNET_FILES = ["fpnet_abo_full_s7.pt", "fpnet_abo_full_s8.pt"]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    code, test_path, sub_path, out_path = (Path(a) for a in sys.argv[1:5])
    w, lock1 = float(sys.argv[5]), sys.argv[6] == "1"
    t0 = time.time()
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    rows = [(m, s, i) for m, raw in zip(sub.molecule_id, sub.smiles) for i, s in enumerate([x for x in raw.split(";") if x][:TOP_N])]
    t = pd.DataFrame(rows, columns=["molecule_id", "smiles", "pos"])
    t["formula"] = [overlay.formula(s) for s in t.smiles]
    scores = overlay.model_scores(t, test_path, code, FP_FILE, FPNET_FILES)
    out, audit = overlay.apply(sub, scores, t, w, TOP_N, lock1)
    audit.update(rows=len(t), nan_rows=int(np.isnan(scores).any(axis=1).sum()), seconds=round(time.time() - t0, 1))
    out.to_csv(out_path, index=False)
    json.dump(audit, open(out_path.parent / "audit.json", "w"))
    print("overlay", json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
