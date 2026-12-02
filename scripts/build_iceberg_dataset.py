"""timsTOF fine-tuning set for ICEBERG in ms-pred's layout (labels.tsv + spec_files.hdf5 of SIRIUS .ms texts).

Spectra: train.parquet rows from `--libs` (default enveda-180, the timsTOF library) with a test adduct, for
`--n-structures` sampled structures. Every structure of every split in data/splits (np_examples, holdout,
sim, lib) is excluded, so the fine-tuned model can be judged on those splits. Peaks: the top-64 cache
(data/interim), as the engines see them. Instrument timsTOF -> QTOF (ICEBERG's instrument vocabulary).
Writes <out>/labels.tsv, <out>/spec_files.hdf5 and <out>/splits/split.tsv (spec, Fold_0; structure-grouped train/val/test).

    python scripts/build_iceberg_dataset.py data/iceberg_ft/e180_30k --n-structures 30000
"""

import argparse
import logging
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.data import PEAKS_INT, PEAKS_MZ, RAW_DIR, ROOT, load_train_meta
from casmi.splits import KEY, TEST_ADDUCTS, Split

log = logging.getLogger(__name__)
SPLITS = ROOT / "data" / "splits"
ADDUCT_MAP = {"[M-2H2O+H]+": "[M-H4O2+H]+", "[M+CH2O2-H]-": "[M+CHO2]-"}  # ms-pred names
MAX_SPECTRA = 8  # per structure


def eval_keys() -> set:
    keys = set()
    for p in sorted(SPLITS.glob("*.npz")):
        keys |= Split.load(p).query_keys
    return keys


def ce_label(ev) -> str:
    ev = [] if ev is None else [float(v) for v in np.atleast_1d(ev) if np.isfinite(v)]
    return f"['{ev[0]:g}']" if len(ev) == 1 else "['nan']"  # stepped or unknown energies: ICEBERG's merged embedding


def ms_text(spec: str, row, formula: str, adduct: str, ce: str, mz: np.ndarray, it: np.ndarray) -> str:
    head = "\n".join(f"#{k} {v}" for k, v in {"compound": spec, "formula": formula, "parentmass": row.precursor_mz,
                                               "ionization": adduct, "smiles": row.normalized_smiles,
                                               "instrumentation": "QTOF"}.items())
    keep = it > 0
    peaks = "\n".join(f"{m:.5f} {i:.6f}" for m, i in zip(mz[keep], it[keep]))
    return f"{head}\n\n>collision {ce.strip(chr(91) + chr(93) + chr(39))} eV\n{peaks}\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--libs", nargs="+", default=["enveda-180"])
    ap.add_argument("--n-structures", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--adducts", nargs="+", default=sorted(TEST_ADDUCTS),
                    help="the MassSpecGym checkpoints know only [M+H]+ and [M+Na]+")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    meta = load_train_meta()
    sel = meta[meta["ingest_lib"].isin(a.libs) & meta["adduct"].isin(a.adducts) & meta[KEY].notna()]
    sel = sel[~sel[KEY].isin(eval_keys())]
    rng = np.random.default_rng(a.seed)
    structs = np.sort(sel[KEY].unique())
    chosen = set(rng.choice(structs, size=min(a.n_structures, len(structs)), replace=False))
    sel = sel[sel[KEY].isin(chosen)]
    sel = sel.groupby(KEY, group_keys=False).apply(lambda g: g.sample(min(len(g), MAX_SPECTRA), random_state=a.seed))
    rows = np.sort(sel.index.to_numpy())
    log.info("%d eligible structures, %d chosen, %d spectra", len(structs), len(chosen), len(rows))
    ce = pq.read_table(RAW_DIR / "train.parquet", columns=["collision_energy_ev"]).column(0).to_numpy(
        zero_copy_only=False)
    mzs, its = np.load(PEAKS_MZ, mmap_mode="r"), np.load(PEAKS_INT, mmap_mode="r")
    formulas = {s: CalcMolFormula(m) for s in meta.loc[rows, "normalized_smiles"].unique()
                if (m := Chem.MolFromSmiles(s)) is not None}
    a.out.mkdir(parents=True, exist_ok=True)
    labels = []
    with h5py.File(a.out / "spec_files.hdf5", "w") as h5:
        for r in rows:
            row = meta.loc[r]
            formula = formulas.get(row.normalized_smiles)
            if formula is None:
                continue
            spec, adduct, ce_r = f"e{r}", ADDUCT_MAP.get(row.adduct, row.adduct), ce_label(ce[r])
            ds = h5.create_dataset(f"{spec}.ms", (1,), dtype=h5py.string_dtype("utf-8"))
            ds[0] = ms_text(spec, row, formula, adduct, ce_r, mzs[r], its[r])
            labels.append({"dataset": "enveda", "spec": spec, "name": spec, "ionization": adduct, "formula": formula,
                           "smiles": row.normalized_smiles, "inchikey": row[KEY], "instrument": "QTOF",
                           "collision_energies": ce_r, "precursor": row.precursor_mz})
    lab = pd.DataFrame(labels)
    lab.to_csv(a.out / "labels.tsv", sep="\t", index=False)
    keys = lab["inchikey"].unique()
    fold = dict(zip(keys, rng.choice(["train", "val", "test"], size=len(keys), p=[0.9, 0.05, 0.05])))
    (a.out / "splits").mkdir(exist_ok=True)
    lab.assign(Fold_0=lab["inchikey"].map(fold))[["spec", "Fold_0"]].to_csv(
        a.out / "splits" / "split.tsv", sep="\t", index=False)
    log.info("wrote %d spectra, %d structures, adducts %s", len(lab), len(keys),
             lab["ionization"].value_counts().to_dict())


if __name__ == "__main__":
    main()
