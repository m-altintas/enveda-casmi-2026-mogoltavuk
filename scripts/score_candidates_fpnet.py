"""FPNet scores for every row of the CV candidate tables, in the layout of score_candidates_dual.py.

Molecule logits follow the public engine (`casmi/engine.py: model_logits`): z = 0.5 * (mean of the per-spectrum
logits + mean of the per-polarity merged-spectrum logits), averaged over the given checkpoints. Per candidate:
`emb` = f.z (the FPNet ranking score) and `tani` = continuous Tanimoto between sigmoid(z) and the candidate bits.

Spectra come from the abo spec cache, whose rows are aligned with train.parquet (checked at start);
logits from casmi.abo.inference, which the Kaggle kernel also uses.
Candidate bits come from results/candabo_<split>.npy (build_candidate_fps.py --abo).
Writes results/cands_<name>_<split>.parquet (molecule, ik14, tani, emb).

Example:
    python scripts/score_candidates_fpnet.py --models fpnet_abo_s7 fpnet_abo_s8 --name fpnetabo2 \
        --splits np_examples holdout_2000_s0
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

from casmi.abo import fpnet  # noqa: E402
from casmi.abo.inference import Spectra, molecule_logits  # noqa: E402
from casmi.data import ROOT, load_train_meta  # noqa: E402
from casmi.fingerprints import tanimoto_to_probs  # noqa: E402
from casmi.splits import KEY, Split  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
CACHE = ROOT / "data" / "external" / "abo-train"


def cache_spectra(n_train_rows: int, train_prec: np.ndarray) -> Spectra:
    """The abo spec cache (row-aligned with train.parquet, checked here) as casmi.abo.inference.Spectra."""
    m = pd.read_parquet(CACHE / "spec_meta.parquet", columns=["precursor_mz", "adduct_ix", "mode", "ce_mean", "ce_n"])
    if len(m) != n_train_rows or not np.allclose(m["precursor_mz"].to_numpy(), train_prec):
        raise ValueError("abo spec cache is not row-aligned with train.parquet")
    return Spectra(off=np.load(CACHE / "spec_off.npy"), mz=np.load(CACHE / "spec_mz.npy", mmap_mode="r"),
                   it=np.load(CACHE / "spec_it.npy", mmap_mode="r"), prec=m["precursor_mz"].to_numpy(np.float64),
                   adduct=m["adduct_ix"].to_numpy(np.int64), mode=m["mode"].to_numpy(np.int64),
                   ce=m["ce_mean"].to_numpy(np.float64), ce_n=m["ce_n"].to_numpy(np.int64))


def score_split(name: str, z: dict[str, np.ndarray], nbits: int) -> pd.DataFrame:
    keys = np.load(RESULTS / f"candfp_{name}_keys.npy")
    packed = np.load(RESULTS / f"candabo_{name}.npy", mmap_mode="r")
    if len(packed) != len(keys) or packed.shape[1] != (nbits + 7) // 8:
        raise ValueError(f"{name}: candabo shape {packed.shape} does not fit {len(keys)} keys / {nbits} bits")
    t = pd.concat([pd.read_parquet(RESULTS / f"table_{name}_{s}.parquet") for s in ("S1", "S2")])
    t = t.assign(sid=structure_ids(t)).drop_duplicates(["molecule_id", "ik14"])
    sid = t["sid"].to_numpy().astype(str)
    t["fp_row"] = np.minimum(np.searchsorted(keys, sid), len(keys) - 1)
    if not (keys[t["fp_row"].to_numpy()] == sid).all():
        raise ValueError(f"{name}: candidate fingerprints are stale; rerun build_candidate_fps.py")
    out = []
    for mol, g in t.groupby("molecule_id", sort=True):
        bits = np.unpackbits(np.asarray(packed[g["fp_row"].to_numpy()]), axis=1)[:, :nbits].astype(np.float32)
        zm = z[mol].astype(np.float32)
        probs = 1.0 / (1.0 + np.exp(-np.clip(zm, -30, 30)))
        out.append(pd.DataFrame({"molecule": mol, "ik14": g["ik14"].to_numpy(),
                                 "tani": tanimoto_to_probs(probs, bits), "emb": bits @ zm}))
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", required=True, help="checkpoint stems in models/")
    ap.add_argument("--name", required=True, help="output tag: results/cands_<name>_<split>.parquet")
    ap.add_argument("--splits", nargs="+", default=["np_examples", "holdout_2000_s0"])
    ap.add_argument("--logits-only", action="store_true",
                    help="only write the molecule logits to results/fpnetz_<name>_<split>.npz (keys, z), e.g. for Engine 2")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bank = fpnet.ModelBank([str(ROOT / "models" / f"{m}.pt") for m in args.models], dev)
    meta = load_train_meta()
    cache = cache_spectra(len(meta), meta["precursor_mz"].to_numpy())
    for name in args.splits:
        rows = Split.load(ROOT / "data" / "splits" / f"{name}.npz").query_rows
        keys = meta[KEY].to_numpy()[rows]
        mol_rows = {k: rows[keys == k] for k in np.unique(keys)}
        z = molecule_logits(bank, cache, mol_rows)
        log.info("%s: logits for %d molecules", name, len(z))
        if args.logits_only:
            mols = sorted(z)
            np.savez(RESULTS / f"fpnetz_{args.name}_{name}.npz", keys=np.array(mols), z=np.stack([z[m] for m in mols]))
            continue
        res = score_split(name, z, bank.nbits)
        res.to_parquet(RESULTS / f"cands_{args.name}_{name}.parquet")
        log.info("%s: %d rows scored", name, len(res))


if __name__ == "__main__":
    main()
