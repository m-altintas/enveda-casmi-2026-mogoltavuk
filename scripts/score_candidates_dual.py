"""Dual-model scores for every row of the CV candidate tables: `tani` (predicted fingerprint vs
candidate Morgan bits) and `emb` (spectrum embedding . structure embedding).

Uses the stored candidate fingerprints (scripts/build_candidate_fps.py). Writes
results/cands_<model>_<split>.parquet (molecule, ik14, tani, emb).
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

from casmi.chem import neutral_mass  # noqa: E402
from casmi.contrastive import embed_structures, load_dual, molecule_outputs  # noqa: E402
from casmi.data import PEAKS_INT, PEAKS_MZ, ROOT, load_train_meta  # noqa: E402
from casmi.fingerprints import tanimoto_to_probs  # noqa: E402
from casmi.fpmodel import adduct_index, featurize  # noqa: E402
from casmi.peakformer import PeakTransformer  # noqa: E402
from casmi.splits import KEY, Split  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"


def query_inputs(meta: pd.DataFrame, rows: np.ndarray, dev, raw: bool = False):
    """Molecule ids and model inputs: featurized tensor, or the raw per-row tensors if `raw`."""
    rows = np.sort(rows)
    q = meta.iloc[rows]
    add = q["adduct"].astype(str).to_numpy()
    prec = q["precursor_mz"].to_numpy(np.float32)
    mass = np.array([neutral_mass(p, a) for p, a in zip(prec, add)], dtype=np.float32)
    mz = np.load(PEAKS_MZ, mmap_mode="r")[rows]
    it = np.load(PEAKS_INT, mmap_mode="r")[rows]
    t = tuple(torch.from_numpy(np.ascontiguousarray(a)).to(dev) for a in (mz, it, prec, adduct_index(add), mass))
    return q[KEY].to_numpy(), (t if raw else featurize(*t))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="fpdual_v1")
    ap.add_argument("--splits", nargs="+", default=["np_examples", "holdout_2000_s0"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = ROOT / "models" / f"{args.model}.pt"
    model, senc = load_dual(path, dev)
    fp_prefix = {"morgan": "candfp", "mfp": "candmfp"}[torch.load(path, map_location="cpu").get("fp_kind", "morgan")]
    meta = load_train_meta()
    for name in args.splits:
        rows = Split.load(ROOT / "data" / "splits" / f"{name}.npz").query_rows
        ids, x = query_inputs(meta, rows, dev, raw=isinstance(model, PeakTransformer))
        mols, probs, embs = molecule_outputs(model, ids, x)
        pos = pd.Series(np.arange(len(mols)), index=mols)
        keys = np.load(RESULTS / f"candfp_{name}_keys.npy")
        packed = np.load(RESULTS / f"{fp_prefix}_{name}.npy")
        n_bits = probs.shape[1]  # 2048 Morgan or the multifp width the model was trained on
        t = pd.concat([pd.read_parquet(RESULTS / f"table_{name}_{s}.parquet") for s in ("S1", "S2")])
        t = t.assign(sid=structure_ids(t)).drop_duplicates(["molecule_id", "ik14"])
        sid = t["sid"].to_numpy().astype(str)
        t["fp_row"] = np.minimum(np.searchsorted(keys, sid), len(keys) - 1)
        if not (keys[t["fp_row"].to_numpy()] == sid).all():
            raise ValueError(f"{name}: candidate fingerprints are stale; rerun build_candidate_fps.py")
        out = []
        for mol, g in t.groupby("molecule_id", sort=True):
            bits = np.unpackbits(packed[g["fp_row"].to_numpy()], axis=1)[:, :n_bits]
            i = pos[mol]
            out.append(pd.DataFrame({"molecule": mol, "ik14": g["ik14"].to_numpy(),
                                     "tani": tanimoto_to_probs(probs[i].astype(np.float32), bits),
                                     "emb": embed_structures(senc, bits, dev) @ embs[i]}))
        res = pd.concat(out, ignore_index=True)
        res.to_parquet(RESULTS / f"cands_{args.model}_{name}.parquet")
        log.info("%s: %d rows scored", name, len(res))


if __name__ == "__main__":
    main()
