"""Kernel-parity ICEBERG / GLACIER scores for the D3 stage-2 clusters (run in casmi-2026, py3.12).

Calls the same packages the pub517p4 ICE/GL cell calls (ahmedberatozer casmi26-iceberg `fuse.run_ice` and
casmi26-glacier `gl_fuse.run_gl`, AS355 policy: GLACIER gets the ICE input), so the scores are `ice_ex_mean` /
`gl_ex_mean`, mean entropy similarity over the molecule's covered spectra, exactly as on Kaggle. Query spectra
are the split's train.parquet rows in test.parquet layout. Writes results/{iceberg,glacier}_k__s2_<split>.parquet
(molecule_id, sid, ex_mean) for scripts/eval_stage2_fm.py --tag _k --feature ex_mean.

    python scripts/fm_kernel_score.py --splits np_examples lib_gnps ...
"""

import argparse
import logging
import sys
import time

import pandas as pd
import pyarrow.parquet as pq

from casmi.data import ROOT

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
ICE_PKG = ROOT / "ref" / "datasets" / "casmi26-iceberg"
GL_PKG = ROOT / "ref" / "datasets" / "casmi26-glacier"
WORK = ROOT / "build" / "fmk_work"
TEST_COLS = ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "ionization_mode", "instrument_type",
             "collision_energy_ev", "collision_energy_orig", "collision_energy_orig_units"]


def test_like(split: str) -> pd.DataFrame:
    """The split's query spectra as test.parquet rows (molecule_id = the split's query key). Peaks come from the
    query table (the runner cleans them again); the small raw columns are read from train.parquet."""
    q = pd.read_parquet(RESULTS / f"iceberg_queries_{split}.parquet",
                        columns=["molecule_id", "row", "mz", "inten", "precursor_mz"])
    small = [c for c in TEST_COLS if c not in ("ms2_mzs", "ms2_normalized_intensities", "precursor_mz")]
    t = pq.read_table(ROOT / "data" / "raw" / "train.parquet", columns=small).to_pandas()
    out = t.iloc[q["row"].to_numpy()].reset_index(drop=True)
    out.insert(0, "molecule_id", q["molecule_id"].astype(str).to_numpy())
    out["ms2_mzs"] = q["mz"].to_numpy()
    out["ms2_normalized_intensities"] = q["inten"].to_numpy()
    out["precursor_mz"] = q["precursor_mz"].to_numpy()
    return out


def score(split: str, budget: float) -> None:
    sys.path[:0] = [str(ICE_PKG), str(GL_PKG)]
    import fuse
    import gl_fuse

    jobs = pd.read_parquet(RESULTS / f"iceberg_jobs_s2_{split}.parquet").sort_values(["molecule_id", "rank"])
    cands = {str(m): list(dict.fromkeys(g["smiles"].astype(str))) for m, g in jobs.groupby("molecule_id", sort=False)}
    items = fuse.build_ice_input(test_like(split), cands, covered_only=True)
    items = [it for it in items if it["spectra"]]
    log.info("%s: %d molecules with a covered spectrum (of %d)", split, len(items), len(cands))
    site = str(WORK / "site")
    for model, run in (("iceberg", fuse.run_ice), ("glacier", gl_fuse.run_gl)):
        t0 = time.time()
        kw = dict(workdir=str(WORK / f"{model}_{split}"), device="cuda", budget_s=budget, site=site, log=None)
        if model == "glacier":
            kw["wheels"] = str(ICE_PKG / "wheels")
        out = (run(str(ICE_PKG if model == "iceberg" else GL_PKG), items, **kw))
        smi2sid = dict(zip(zip(jobs["molecule_id"].astype(str), jobs["smiles"].astype(str)), jobs["sid"].astype(str)))
        rows = [(m, smi2sid[(m, s)], v) for m, d in out.items() for s, v in (d or {}).items() if (m, s) in smi2sid]
        df = pd.DataFrame(rows, columns=["molecule_id", "sid", "ex_mean"])
        df.to_parquet(RESULTS / f"{model}_k__s2_{split}.parquet", index=False)
        log.info("%s %s: %d scores, %d non-null, %.0fs", split, model, len(df), int(df["ex_mean"].notna().sum()),
                 time.time() - t0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--budget", type=float, default=0.0, help="runner time budget in s (0 = none)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for s in a.splits:
        score(s, a.budget)


if __name__ == "__main__":
    main()
