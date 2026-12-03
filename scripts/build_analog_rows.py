"""Training rows for our own analog ranker (prize-eligible replacement for v66ag's analog_ranker3.txt).

Runs v66ag's public analog code (Apache 2.0) exactly as the kernel does: library = train.parquet without
enveda-180, mass-shifted neighbours, generated analogs, ranker features. Queries are fold-0 structures of
dmitriigluzdov's identity-disjoint split, so the fold-0 FPNet (fpnet_fold0.pt) never saw them; the query's own
structure is excluded from the library. One row per (query, candidate ik14); label = candidate is the answer.

    python scripts/build_analog_rows.py results/analog_rows.parquet --n-e180 2000 --n-lib 2000 --workers 10

Writes the rows parquet and `<out>_queries.parquet` (query spectra, molecule_id = qid) for analog_fpnet.py.
"""

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V66AG = ROOT / "ref/notebooks/dennis6886__v11/decoded/v66ag_files"
SPLIT = ROOT / "data/external/fold_safe_fpnet/split.parquet"
TRAIN = ROOT / "data/raw/train.parquet"
COLS = ["ingest_lib", "inchikey14", "adduct", "ionization_mode", "precursor_mz", "ms2_mzs",
        "ms2_normalized_intensities", "base_peak_intensity", "collision_energy_ev"]

sys.path.insert(0, str(V66AG))
import analog_core as ac  # noqa: E402

LIB = None


def pick_queries(n_e180: int, n_lib: int, seed: int) -> pd.DataFrame:
    """Spectra of sampled fold-0 structures: n_e180 from enveda-180 (timsTOF like the test), n_lib from the rest."""
    hold = pd.read_parquet(SPLIT)
    hold = set(hold.inchikey14[hold.fold == "hold"])
    idx = pd.read_parquet(TRAIN, columns=["ingest_lib", "inchikey14", "adduct"])
    idx = idx[idx.inchikey14.isin(hold) & idx.adduct.isin(list(ac.ADDUCT_MASS))]
    rng = np.random.default_rng(seed)
    is_e = idx.ingest_lib == "enveda-180"
    is_o = ~idx.ingest_lib.isin(["enveda-180", "enveda-np-examples"])
    ks_e = rng.permutation(np.sort(idx.inchikey14[is_e].unique()))[:n_e180]
    ks_o = rng.permutation(np.setdiff1d(idx.inchikey14[is_o].unique(), ks_e))[:n_lib]
    keep = list(ks_e) + list(ks_o)
    df = pd.read_parquet(TRAIN, columns=COLS, filters=[("inchikey14", "in", keep)])
    df = df[df.adduct.isin(list(ac.ADDUCT_MASS))]
    e180 = df[(df.ingest_lib == "enveda-180") & df.inchikey14.isin(ks_e)]
    other = df[~df.ingest_lib.isin(["enveda-180", "enveda-np-examples"]) & df.inchikey14.isin(ks_o)]
    q = pd.concat([e180.assign(src="e180"), other.assign(src="lib")])
    q["molecule_id"] = q.src + ":" + q.inchikey14
    return q.reset_index(drop=True)


def query_specs(sub: pd.DataFrame):
    out = []
    for r in sub.sort_values("base_peak_intensity", ascending=False).itertuples(index=False):
        m, i = ac.top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
        if len(m) >= 3:
            out.append((r.adduct, float(r.precursor_mz), m, i))
    return out


def one_query(args):
    qid, ik, qspecs = args
    sidx = LIB.ik_to_struct.get(ik, -1)
    try:
        dm, _ = ac.direct_match(LIB, qspecs, exclude_struct=sidx)
        nb = ac.neighbours(LIB, qspecs, exclude_struct=sidx)
        cands = ac.generate_candidates(LIB, nb) if nb else None
        if cands is None or cands.empty:
            return qid, None, dict(n_nb=len(nb), direct=dm)
        f = ac.features(cands, qspecs, frag_cache={})
    except Exception as exc:  # noqa: BLE001 - a failing query is logged, not fatal
        print("query failed", qid, repr(exc), flush=True)
        return qid, None, dict(error=repr(exc))
    f["qid"] = qid
    f["label"] = (f.ik14 == ik).astype(np.int8)
    f["direct"] = dm
    return qid, f, dict(n_nb=len(nb), direct=dm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n-e180", type=int, default=2000)
    ap.add_argument("--n-lib", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    global LIB
    t0 = time.time()
    q = pick_queries(a.n_e180, a.n_lib, a.seed)
    out = Path(a.out)
    q.to_parquet(out.with_name(out.stem + "_queries.parquet"), index=False)
    print(f"queries: {q.molecule_id.nunique()} molecules, {len(q)} spectra ({time.time() - t0:.0f}s)", flush=True)
    LIB = ac.library_from_parquet(str(TRAIN))
    LIB.ik_to_struct = {k: i for i, k in enumerate(LIB.structs.ik14)}
    print(f"library {len(LIB.prec):,} spectra / {len(LIB.structs):,} structures ({time.time() - t0:.0f}s)", flush=True)
    jobs = [(qid, sub.inchikey14.iloc[0], query_specs(sub)) for qid, sub in q.groupby("molecule_id", sort=False)]
    jobs = [j for j in jobs if j[2]]
    rows, meta = [], []
    with Pool(a.workers) as pool:
        for k, (qid, f, m) in enumerate(pool.imap_unordered(one_query, jobs, chunksize=4)):
            meta.append(dict(qid=qid, **m))
            if f is not None:
                rows.append(f)
            if (k + 1) % 200 == 0:
                print(f"{k + 1}/{len(jobs)} queries ({time.time() - t0:.0f}s)", flush=True)
    res = pd.concat(rows, ignore_index=True)
    res["path_code"] = res.path_code.astype(str)
    res.to_parquet(out, index=False)
    pd.DataFrame(meta).to_parquet(out.with_name(out.stem + "_meta.parquet"), index=False)
    pos = res.groupby("qid").label.max()
    print(f"rows {len(res):,}, groups {len(pos)}, answer generated in {int(pos.sum())} "
          f"({pos.mean():.3f}); queries {len(jobs)}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
