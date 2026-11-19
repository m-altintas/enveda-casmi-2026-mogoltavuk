"""Pseudo-competition directory from a CV split, so Kaggle inference code runs unchanged.

test.parquet = the split's query spectra (molecule_id = metric key), train.parquet = the
scenario's reference rows restricted to the query mass windows (the only rows inference reads),
solution.csv = the answers in the metric's format. Score with scripts/score_submission.py.

Usage: python scripts/make_pseudo_comp.py np_examples S1
"""

import logging
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from casmi.chem import in_any_window, neutral_mass
from casmi.data import RAW_DIR, ROOT, STRUCTURE_MASS, load_train_meta
from casmi.splits import KEY, Split

log = logging.getLogger(__name__)
TEST_COLUMNS = ["spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct",
                "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_orig",
                "collision_energy_ev", "collision_energy_orig_units"]
PPM = 10.0


def take_rows(path, rows: np.ndarray, columns=None) -> pa.Table:
    """Rows (sorted positional ids) of a parquet file, streamed by row group."""
    f = pq.ParquetFile(path)
    out, start = [], 0
    for g in range(f.metadata.num_row_groups):
        n = f.metadata.row_group(g).num_rows
        sel = rows[(rows >= start) & (rows < start + n)] - start
        if len(sel):
            out.append(f.read_row_group(g, columns=columns).take(pa.array(sel)))
        start += n
    return pa.concat_tables(out)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    name, scenario = sys.argv[1], sys.argv[2]
    out = ROOT / "data" / "pseudo" / f"{name}_{scenario}"
    out.mkdir(parents=True, exist_ok=True)
    meta = load_train_meta()
    meta["mass"] = meta["normalized_smiles"].map(pd.read_parquet(STRUCTURE_MASS).set_index("normalized_smiles")["mass"])
    split = Split.load(ROOT / "data" / "splits" / f"{name}.npz")

    q_rows = np.sort(split.query_rows)
    q = meta.iloc[q_rows]
    test = take_rows(RAW_DIR / "train.parquet", q_rows).to_pandas()
    test.insert(0, "molecule_id", q[KEY].to_numpy())
    test["spectrum_id"] = [f"s_{i}" for i in q_rows]
    test = test[["molecule_id"] + TEST_COLUMNS]
    test.to_parquet(out / "test.parquet", index=False)

    masses = np.array([neutral_mass(p, a) for p, a in zip(q["precursor_mz"], q["adduct"].astype(str))])
    ref = split.reference_rows(meta, scenario)
    ref = np.sort(ref[in_any_window(meta["mass"].to_numpy()[ref], masses, PPM)])
    excluded = split.excluded_structures(scenario)
    ref = ref[~meta[KEY].iloc[ref].isin(excluded).to_numpy()]
    take_rows(RAW_DIR / "train.parquet", ref).to_pandas().to_parquet(out / "train.parquet", index=False)

    sol = pd.DataFrame({"molecule_id": list(split.truth), "smiles": list(split.truth.values())})
    sol.to_csv(out / "solution.csv", index=False)
    log.info("%s: %d test spectra, %d molecules, %d reference rows", out, len(test), len(sol), len(ref))


if __name__ == "__main__":
    main()
