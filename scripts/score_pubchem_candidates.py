"""Score PubChem window candidates of every CV query molecule with the fingerprint model.

Per molecule: fingerprint probabilities are averaged over its spectra; candidates are the
PubChem window (10 ppm by default) capped at the `--cap` best-documented structures; each
candidate gets the continuous Tanimoto to the prediction. No spectral library is used, so this
is the S2 setting (answer never in the reference library); the answer may or may not be in
PubChem.

Writes results/cands_<model>_<split>.parquet (molecule, ik14, part, row, lsid, lpmid, tani, hit).
"""

import argparse
import logging
import os
import time

import numpy as np
import pandas as pd
import torch

from casmi.chem import neutral_mass
from casmi.data import PEAKS_INT, PEAKS_MZ, ROOT, load_train_meta
from casmi.fingerprints import morgan_bits, tanimoto_to_probs
from casmi.fpmodel import FingerprintMLP, adduct_index, featurize
from casmi.pubchem import CandidateDB
from casmi.splits import KEY, Split

log = logging.getLogger(__name__)
PRIOR_DIR = ROOT / "data" / "external" / "pubchem_prior"
SPLITS = ROOT / "data" / "splits"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"


def predict(model: FingerprintMLP, meta: pd.DataFrame, rows: np.ndarray, dev) -> pd.DataFrame:
    """Mean fingerprint probabilities per molecule (index = metric key)."""
    rows = np.sort(rows)
    q = meta.iloc[rows]
    mz = np.load(PEAKS_MZ, mmap_mode="r")[rows]
    it = np.load(PEAKS_INT, mmap_mode="r")[rows]
    add = q["adduct"].astype(str).to_numpy()
    prec = q["precursor_mz"].to_numpy(np.float32)
    mass = np.array([neutral_mass(p, a) for p, a in zip(prec, add)], dtype=np.float32)
    with torch.no_grad():
        x = featurize(*(torch.from_numpy(np.asarray(a)).to(dev) for a in (mz, it, prec, adduct_index(add), mass)))
        probs = torch.sigmoid(model(x).float()).cpu().numpy()
    df = pd.DataFrame(probs, index=q[KEY].to_numpy())
    out = df.groupby(level=0).mean()
    out["mass"] = pd.Series(mass, index=q[KEY].to_numpy()).groupby(level=0).median()
    return out


def answer_keys(meta: pd.DataFrame, split: Split) -> dict[str, set[str]]:
    q = meta.iloc[split.query_rows]
    keys = q.groupby(KEY)["inchikey14"].agg(set).to_dict()
    return {k: v | {k} for k, v in keys.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="fpmlp_v1")
    p.add_argument("--ppm", type=float, default=10.0)
    p.add_argument("--cap", type=int, default=5000)
    p.add_argument("--splits", nargs="+", default=["np_examples", "holdout_2000_s0"])
    p.add_argument("--out-tag", default=None, help="file tag (default: model name)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(MODELS / f"{args.model}.pt", map_location=dev)
    model = FingerprintMLP(hidden=ckpt["hidden"]).to(dev).eval()
    model.load_state_dict(ckpt["state"])
    meta = load_train_meta()
    db = CandidateDB.open(PRIOR_DIR)
    jobs = max(1, (os.cpu_count() or 2) - 2)
    for name in args.splits:
        start = time.time()
        split = Split.load(SPLITS / f"{name}.npz")
        pred = predict(model, meta, split.query_rows, dev)
        keys = answer_keys(meta, split)
        frames = []
        for i, (mol, r) in enumerate(pred.iterrows()):
            w = db.window(r["mass"], args.ppm)
            if w.empty:
                continue
            w = w.sort_values(["lsid", "lpmid"], ascending=False, kind="stable").head(args.cap)
            bits = morgan_bits(w["smiles"].tolist(), n_jobs=jobs if len(w) > 4000 else 1, chunk=2000)
            w = w.drop(columns="smiles").assign(
                molecule=mol,
                tani=tanimoto_to_probs(r.drop("mass").to_numpy(np.float32), bits),
                hit=w["ik14"].isin(keys[mol]).to_numpy(),
            )
            frames.append(w)
            if i % 200 == 0:
                log.info("%s %d/%d %.0fs", name, i, len(pred), time.time() - start)
        out = pd.concat(frames, ignore_index=True)
        out.to_parquet(RESULTS / f"cands_{args.out_tag or args.model}_{name}.parquet")
        log.info("%s done: %d candidates, %.0fs", name, len(out), time.time() - start)


if __name__ == "__main__":
    main()
