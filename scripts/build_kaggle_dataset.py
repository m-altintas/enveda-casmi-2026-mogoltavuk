"""Assemble the private Kaggle dataset: src/casmi, structures.parquet and the ranker model.

structures.parquet: normalized_smiles, ik14c, mass and the raw inchikey14 seen in train (used to
join library candidates to PubChem rows).
"""

import argparse
import json
import shutil

from pathlib import Path

import numpy as np
import pandas as pd

from casmi.data import CANONICAL_KEYS, RAW_DIR, ROOT, STRUCTURE_MASS

OUT = ROOT / "build" / "kaggle_dataset"
SLUG = "maltintas/casmi-mogoltavuk-code"
RANKER = "dualana"  # models/ranker_<RANKER>_all.txt
FP_MODEL = "fpdual_v1"  # models/<FP_MODEL>.pt, shipped as fpmodel.pt (None to skip)


def write_engine2(splits: list[str], out: Path) -> None:
    """casmi.engine2.runtime inputs: the ranker rows of the given splits and the abo-v2-pool files it reads."""
    parts = [np.load(ROOT / "results" / f"e2rows_{s}.npz", allow_pickle=True) for s in splits]
    np.savez(out / "e2train.npz", **{k: np.concatenate([p[k] for p in parts]) for k in ("Xpv", "Xours", "Y", "S")})
    pool = out / "abo-v2-pool"
    pool.mkdir()
    for name in ("pool_fp.npy", "pool_meta.parquet", "fp_bits.npy"):
        shutil.copy(ROOT / "data" / "external" / "abo-v2-pool" / name, pool / name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ranker", default=f"ranker_{RANKER}_all", help="model file stem under models/")
    ap.add_argument("--fp-model", default=FP_MODEL, help="model file stem under models/, or 'none'")
    ap.add_argument("--extra-models", nargs="*", default=[], help="more spectrum models, shipped as <stem>.pt (probes)")
    ap.add_argument("--extra-rankers", nargs="*", default=[], help="more model stems, shipped as <stem>.txt (probes)")
    ap.add_argument("--fpnet-models", nargs="*", default=[],
                    help="FPNet (casmi.abo) checkpoint stems under models/, shipped as <stem>.pt with fp_bits.npy")
    ap.add_argument("--wheels", nargs="*", default=[],
                    help="wheel files under data/external/wheels/ shipped for offline pip install (e.g. ms_entropy)")
    ap.add_argument("--engine2", nargs="*", default=[],
                    help="Engine 2 row splits (results/e2rows_<split>.npz) shipped as e2train.npz, with the pool files")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(ROOT / "src" / "casmi", out / "src" / "casmi", ignore=shutil.ignore_patterns("__pycache__"))
    keys = pd.read_parquet(CANONICAL_KEYS)
    mass = pd.read_parquet(STRUCTURE_MASS)
    s = keys.merge(mass, on="normalized_smiles", how="outer")
    # Raw InChIKey14 per metric key: the most common one over all train rows, exactly as CV
    # (scripts/build_candidate_tables.py) joins library candidates to PubChem rows.
    raw = pd.read_parquet(RAW_DIR / "train.parquet", columns=["normalized_smiles", "inchikey14"])
    raw = raw.merge(keys, on="normalized_smiles").groupby("ik14c")["inchikey14"].agg(lambda x: x.value_counts().index[0])
    s["inchikey14"] = s["ik14c"].map(raw)
    s.to_parquet(out / "structures.parquet", index=False)
    shutil.copy(ROOT / "models" / f"{args.ranker}.txt", out / "ranker.txt")
    for stem in args.extra_rankers:
        shutil.copy(ROOT / "models" / f"{stem}.txt", out / f"{stem}.txt")
    for stem in args.extra_models:
        shutil.copy(ROOT / "models" / f"{stem}.pt", out / f"{stem}.pt")
    shutil.copy(ROOT / "data" / "interim" / "mfp_bits.npy", out / "mfp_bits.npy")  # casmi.multifp columns
    for stem in args.fpnet_models:
        shutil.copy(ROOT / "models" / f"{stem}.pt", out / f"{stem}.pt")
    if args.fpnet_models:  # FPNet target columns (public casmi26-v2-pool `fp_bits.npy`)
        shutil.copy(ROOT / "data" / "external" / "abo-v2-pool" / "fp_bits.npy", out / "fp_bits.npy")
    for name in args.wheels:
        shutil.copy(ROOT / "data" / "external" / "wheels" / name, out / name)
    if args.engine2:
        write_engine2(args.engine2, out)
    if args.fp_model != "none":
        shutil.copy(ROOT / "models" / f"{args.fp_model}.pt", out / "fpmodel.pt")
    meta = {"title": "casmi-mogoltavuk-code", "id": SLUG, "licenses": [{"name": "other"}]}
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
