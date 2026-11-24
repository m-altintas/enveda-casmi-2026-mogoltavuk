"""Test-like spectral validation (casmi.specval) of saved spectrum-model checkpoints.

For each model: MRR and top-1 of the answer among the S2 PubChem candidates of np_examples and
holdout_2000_s0, by embedding and by predicted-fingerprint Tanimoto, spectral scores only.
`--within-formula` adds the same sets restricted to the answer's formula (`<name>_wf`).
Writes results/specval_<model>.json.
"""

import argparse
import json
import logging

import numpy as np
import torch

from casmi.chem import neutral_mass
from casmi.contrastive import load_dual
from casmi.data import PEAKS_INT, PEAKS_MZ, ROOT, load_train_meta
from casmi.fpmodel import adduct_index, featurize
from casmi.peakformer import PeakTransformer
from casmi.specval import evaluate, load_candidate_set

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
SPLITS = ROOT / "data" / "splits"


def row_inputs(dev: torch.device):
    """inputs(rows, raw) -> model input tuple for train rows (peaks memory-mapped)."""
    meta = load_train_meta()
    add = meta["adduct"].astype(str).to_numpy()
    prec = meta["precursor_mz"].to_numpy(np.float32)
    mz = np.load(PEAKS_MZ, mmap_mode="r")
    it = np.load(PEAKS_INT, mmap_mode="r")

    def inputs(rows: np.ndarray, raw: bool) -> tuple:
        mass = np.array([neutral_mass(p, a) for p, a in zip(prec[rows], add[rows])], dtype=np.float32)
        t = tuple(torch.from_numpy(np.ascontiguousarray(a)).to(dev) for a in
                  (mz[rows], it[rows].astype(np.float32), prec[rows], adduct_index(add[rows]), mass))
        return t if raw else (featurize(*t),)

    return inputs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--holdout-mols", type=int, default=None, help="subsample holdout molecules")
    ap.add_argument("--fp-kind", choices=("morgan", "mfp"), default="morgan", help="candidate fingerprints the models use")
    ap.add_argument("--within-formula", action="store_true", help="also score within the answer's formula")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kw = dict(fp_kind=args.fp_kind)
    sets = [load_candidate_set("np_examples", RESULTS, SPLITS, **kw),
            load_candidate_set("holdout_2000_s0", RESULTS, SPLITS, max_mols=args.holdout_mols, **kw)]
    if args.within_formula:
        sets += [load_candidate_set("np_examples", RESULTS, SPLITS, within_formula=True, **kw),
                 load_candidate_set("holdout_2000_s0", RESULTS, SPLITS, max_mols=args.holdout_mols, within_formula=True, **kw)]
    for cs in sets:
        log.info("%s: %d molecules, %d candidates, %d query spectra", cs.name, len(cs.mols), len(cs.packed),
                 len(cs.query_rows))
    inputs = row_inputs(dev)
    for name in args.models:
        model, senc = load_dual(ROOT / "models" / f"{name}.pt", dev)
        raw = isinstance(model, PeakTransformer)
        res = {}
        for cs in sets:
            res |= evaluate(cs, model, senc, lambda r: inputs(r, raw), dev)
        print(name, json.dumps({k: round(v, 4) for k, v in res.items()}))
        (RESULTS / f"specval_{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
