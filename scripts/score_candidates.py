"""Fingerprint-model scores (`tani`) for every row of the CV candidate tables.

Uses the stored candidate fingerprints (scripts/build_candidate_fps.py), so a new model costs one
forward pass and a matrix product per molecule. Writes results/cands_<model>_<split>.parquet
(molecule, ik14, tani), the file train_ranker.py and eval_fusion.py join on.
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from build_candidate_fps import structure_ids  # noqa: E402
from score_pubchem_candidates import predict  # noqa: E402

from casmi.data import ROOT, load_train_meta  # noqa: E402
from casmi.fingerprints import N_BITS, tanimoto_to_probs  # noqa: E402
from casmi.fpmodel import FingerprintMLP  # noqa: E402
from casmi.splits import Split  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
SPLITS = ROOT / "data" / "splits"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="fpmlp_v1")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(MODELS / f"{args.model}.pt", map_location=dev)
    model = FingerprintMLP(hidden=ckpt["hidden"]).to(dev).eval()
    model.load_state_dict(ckpt["state"])
    meta = load_train_meta()
    for name in ("np_examples", "holdout_2000_s0"):
        pred = predict(model, meta, Split.load(SPLITS / f"{name}.npz").query_rows, dev).drop(columns="mass")
        keys = np.load(RESULTS / f"candfp_{name}_keys.npy")
        packed = np.load(RESULTS / f"candfp_{name}.npy")
        t = pd.concat([pd.read_parquet(RESULTS / f"table_{name}_{s}.parquet") for s in ("S1", "S2")])
        t = t.assign(sid=structure_ids(t)).drop_duplicates(["molecule_id", "ik14"])
        sid = t["sid"].to_numpy().astype(str)
        t["fp_row"] = np.minimum(np.searchsorted(keys, sid), len(keys) - 1)
        if not (keys[t["fp_row"].to_numpy()] == sid).all():
            raise ValueError(f"{name}: candidate fingerprints are stale; rerun build_candidate_fps.py")
        out = []
        for mol, g in t.groupby("molecule_id", sort=True):
            bits = np.unpackbits(packed[g["fp_row"].to_numpy()], axis=1)[:, :N_BITS]
            out.append(pd.DataFrame({"molecule": mol, "ik14": g["ik14"].to_numpy(),
                                     "tani": tanimoto_to_probs(pred.loc[mol].to_numpy(np.float32), bits)}))
        res = pd.concat(out, ignore_index=True)
        res.to_parquet(RESULTS / f"cands_{args.model}_{name}.parquet")
        log.info("%s: %d rows scored", name, len(res))


if __name__ == "__main__":
    main()
