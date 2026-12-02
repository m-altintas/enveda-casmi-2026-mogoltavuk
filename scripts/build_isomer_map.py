"""Formula -> isomer map for ICEBERG's contrastive decoys, from our candidate pool (abo-v2-pool).

ms-pred's predict_gen draws half of its decoys from a PubChem formula map (HDF5: key = uncharged formula,
value = JSON list of [smiles, inchikey]); we have no PubChem dump, and our own pool is the candidate
distribution the model will rank at test time anyway. Structures of every split in data/splits are left
out, so the evaluation answers are never trained as negatives.

    python scripts/build_isomer_map.py data/iceberg_ft/pool_isomers.hdf5
"""

import argparse
import json
import logging
from multiprocessing import Pool
from pathlib import Path

import h5py
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.data import ROOT
from casmi.splits import Split

log = logging.getLogger(__name__)
POOL_DIR = ROOT / "data" / "external" / "abo-v2-pool"
SPLITS = ROOT / "data" / "splits"


def formula(smi: str) -> str | None:
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smi)
    return CalcMolFormula(m) if m is not None else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    pool = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key", "smiles"])
    held = set().union(*(Split.load(p).query_keys for p in sorted(SPLITS.glob("*.npz"))))
    pool = pool[~pool["key"].isin(held)]
    with Pool(a.workers) as mp:
        pool["formula"] = mp.map(formula, pool["smiles"].tolist(), chunksize=2000)
    pool = pool.dropna(subset=["formula"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    dt = h5py.special_dtype(vlen=str)
    with h5py.File(a.out, "w") as h5:
        for f, g in pool.groupby("formula"):
            ds = h5.create_dataset(f, (1,), dtype=dt, compression="gzip")
            ds[0] = json.dumps(g[["smiles", "key"]].values.tolist())
    log.info("%d structures (%d held out), %d formulas", len(pool), len(held), pool["formula"].nunique())


if __name__ == "__main__":
    main()
