"""Entropy library and analog features for the CV candidate tables (casmi.entropy_features).

Reads results/entropy_<split>.parquet (build_entropy_cache.py). Per scenario:
- library: window rows allowed by the scenario's reference -> ent_max, ent_hyb, ent_mean per
  candidate structure, joined on the raw InChIKey14 as merge_tables does;
- analogs: the scenario's analog rows -> the --n-analogs best other structures by hybrid
  similarity -> eana_max, eana_w3, eana_w6 (Tanimoto weighted by sim^3 / sim^6) per candidate and
  eana_best (best analog similarity) per molecule.
Logs standalone MRR against the binned-cosine features (cos for S1, ana_w for S2).

Writes results/entfeat_<split>_<scenario>.parquet (molecule_id, ik14 + ENTROPY columns).
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_candidate_fps import structure_ids  # noqa: E402

from casmi.data import INTERIM_DIR, ROOT, load_train_meta  # noqa: E402
from casmi.entropy_features import ANA_COLS, LIB_COLS, candidate_features  # noqa: E402
from casmi.fingerprints import N_BITS  # noqa: E402
from casmi.fusion import expected_ranks, mrr_from_ranks  # noqa: E402
from casmi.splits import KEY, Split  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
SPLITS = ROOT / "data" / "splits"
def standalone(t: pd.DataFrame, col: str, n: int) -> float:
    score = t[col].fillna(-1.0).to_numpy()
    return mrr_from_ranks(expected_ranks(t["molecule_id"].to_numpy(), score, t["hit"].to_numpy()), n)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", nargs="+", default=["np_examples", "holdout_2000_s0", "sim3000_s1_k0",
                                                    "sim3000_s1_k1", "sim3000_s1_k2", "sim3000_s1_k3"])
    ap.add_argument("--n-analogs", type=int, default=20)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    meta = load_train_meta()
    keys = meta[KEY]
    raw_key = meta.groupby(KEY)["inchikey14"].agg(lambda s: s.value_counts().index[0])
    fp_keys = pd.read_parquet(INTERIM_DIR / "train_fp_keys.parquet")
    fp_row = pd.Series(np.arange(len(fp_keys)), index=fp_keys["ik14c"])
    train_fp = np.load(INTERIM_DIR / "train_fp.npy", mmap_mode="r")
    for name in args.splits:
        split = Split.load(SPLITS / f"{name}.npz")
        cache = pd.read_parquet(RESULTS / f"entropy_{name}.parquet")
        q_mol = keys.iloc[split.query_rows].set_axis(split.query_rows)
        ref_key = keys.iloc[np.unique(cache["ref_row"])]
        cand_keys = np.load(RESULTS / f"candfp_{name}_keys.npy")
        cand_fp = np.load(RESULTS / f"candfp_{name}.npy")
        for scen in ("S1", "S2"):
            win = cache[cache["kind"] == "win"]
            if scen == "S2":
                win = win[np.isin(win["ref_row"], split.reference_rows(meta, "S2"))]
            t = pd.read_parquet(RESULTS / f"table_{name}_{scen}.parquet",
                                columns=["molecule_id", "ik14", "part", "row", "lib_key", "cos", "hit"])
            sid = structure_ids(t).to_numpy().astype(str)
            pos = np.minimum(np.searchsorted(cand_keys, sid), len(cand_keys) - 1)
            if not (cand_keys[pos] == sid).all():
                raise ValueError(f"{name}: candidate fingerprints are stale; rerun build_candidate_fps.py")
            feats = candidate_features(t["molecule_id"].to_numpy(), t["ik14"].to_numpy(), cand_fp[pos], win,
                                       cache[cache["kind"] == scen], q_mol, ref_key, raw_key, fp_row.index,
                                       lambda ks: train_fp[fp_row[ks].to_numpy()], args.n_analogs, N_BITS)
            t = pd.concat([t, feats], axis=1)
            t = t.sort_values("molecule_id", kind="stable").reset_index(drop=True)
            n = len(split.truth)
            msg = {c: round(standalone(t, c, n), 4) for c in ("cos",) + LIB_COLS + ANA_COLS[:3]}
            old = RESULTS / f"analog_{name}_{scen}.parquet"
            if old.exists():
                o = t[["molecule_id", "ik14", "hit"]].merge(
                    pd.read_parquet(old, columns=["molecule_id", "ik14", "ana_w", "ana_max"]).drop_duplicates(["molecule_id", "ik14"]),
                    on=["molecule_id", "ik14"], how="left")
                msg.update({c: round(standalone(o, c, n), 4) for c in ("ana_w", "ana_max")})
            log.info("%s/%s standalone MRR: %s", name, scen, msg)
            out = t[["molecule_id", "ik14", *LIB_COLS, *ANA_COLS]].drop_duplicates(["molecule_id", "ik14"])
            out.to_parquet(RESULTS / f"entfeat_{name}_{scen}.parquet", index=False)


if __name__ == "__main__":
    main()
