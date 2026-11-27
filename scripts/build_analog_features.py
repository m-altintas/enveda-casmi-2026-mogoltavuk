"""Analog-support features for the CV candidate tables (casmi.analogs).

For each split and scenario: every query spectrum is compared, by binned cosine, with the
scenario's reference spectra of the same ionization mode at any mass; each molecule keeps its
--n-analogs best analog structures. Each candidate then gets `ana_max` (max Tanimoto to an analog
structure) and `ana_w` (cos^4-weighted mean Tanimoto), and each molecule `ana_cos` (its best
analog cosine). The reference set is `Split.reference_rows`, so S2 never sees any spectrum of a
split structure.

Writes results/analog_<split>_<scenario>.parquet (molecule_id, ik14, ana_max, ana_w, ana_cos).

With --sim dreams the similarity is DreaMS embedding cosine (--emb, from scripts/embed_dreams_ts.py
over positive train rows), positive mode only, and the output is results/danalog_<split>_<scenario>.parquet
with columns dana_max, dana_w, dana_cos.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_candidate_fps import structure_ids  # noqa: E402

from casmi.analogs import analog_scores, dense_top, empty_top, merge_top, molecule_analogs, top_analogs  # noqa: E402
from casmi.data import INTERIM_DIR, PEAKS_INT, PEAKS_MZ, ROOT, load_train_meta  # noqa: E402
from casmi.fingerprints import N_BITS  # noqa: E402
from casmi.peaks import binned_matrix  # noqa: E402
from casmi.splits import KEY, Split  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
REF_CHUNK = 100_000
Q_CHUNK = 1_000


def search(q_rows: np.ndarray, ref_rows: np.ndarray, mz, it, k: int):
    """Top-k reference positions (into ref_rows) and cosines for each query row."""
    q = binned_matrix(np.asarray(mz[q_rows]), np.asarray(it[q_rows], dtype=np.float32))
    best_idx, best_cos = empty_top(len(q_rows), k)
    for s in range(0, len(ref_rows), REF_CHUNK):
        r = ref_rows[s:s + REF_CHUNK]
        ref = binned_matrix(np.asarray(mz[r]), np.asarray(it[r], dtype=np.float32))
        for a in range(0, len(q_rows), Q_CHUNK):
            idx, cos = top_analogs(q[a:a + Q_CHUNK], ref, k, chunk=REF_CHUNK, offset=s)
            best_idx[a:a + Q_CHUNK], best_cos[a:a + Q_CHUNK] = merge_top(
                best_idx[a:a + Q_CHUNK], best_cos[a:a + Q_CHUNK], idx, cos, k)
    return best_idx, best_cos


class EmbRows:
    """Rows `pos` of an embedding memmap, read one slice at a time (dense_top's chunks)."""

    def __init__(self, emb: np.ndarray, pos: np.ndarray):
        self.emb, self.pos = emb, pos

    def __len__(self) -> int:
        return len(self.pos)

    def __getitem__(self, sl: slice) -> np.ndarray:
        return np.asarray(self.emb[self.pos[sl]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=int, default=20, help="analog spectra kept per query spectrum")
    ap.add_argument("--n-analogs", type=int, default=10, help="analog structures kept per molecule")
    ap.add_argument("--splits", nargs="+", default=["np_examples", "holdout_2000_s0"])
    ap.add_argument("--sim", choices=("binned", "dreams"), default="binned")
    ap.add_argument("--emb", type=Path, default=INTERIM_DIR / "dreams" / "train_pos_emb.npy",
                    help="DreaMS embeddings; row i belongs to train row --emb-rows[i]")
    ap.add_argument("--emb-rows", type=Path, default=INTERIM_DIR / "dreams" / "train_pos_rows.npy")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    meta = load_train_meta()
    mz = np.load(PEAKS_MZ, mmap_mode="r")
    it = np.load(PEAKS_INT, mmap_mode="r")
    fp_keys = pd.read_parquet(INTERIM_DIR / "train_fp_keys.parquet")
    fp_row = pd.Series(np.arange(len(fp_keys)), index=fp_keys["ik14c"])
    train_fp = np.load(INTERIM_DIR / "train_fp.npy", mmap_mode="r")
    keys = meta[KEY].to_numpy()
    mode = meta["ionization_mode"].astype(str).to_numpy()
    if args.sim == "dreams":
        emb = np.load(args.emb, mmap_mode="r")
        emb_pos = np.full(len(meta), -1, np.int64)
        emb_pos[np.load(args.emb_rows)] = np.arange(len(emb))
    prefix, out_name = ("ana", "analog") if args.sim == "binned" else ("dana", "danalog")
    for name in args.splits:
        split = Split.load(ROOT / "data" / "splits" / f"{name}.npz")
        q_rows = np.sort(split.query_rows)
        cand_keys = np.load(RESULTS / f"candfp_{name}_keys.npy")
        cand_fp = np.load(RESULTS / f"candfp_{name}.npy")
        for scenario in ("S1", "S2"):
            start = time.time()
            ref_rows = split.reference_rows(meta, scenario)
            ref_rows = ref_rows[pd.notna(keys[ref_rows])]
            frames = []
            for m in np.unique(mode[q_rows]):
                qr, rr = q_rows[mode[q_rows] == m], ref_rows[mode[ref_rows] == m]
                if args.sim == "dreams":
                    qr, rr = qr[emb_pos[qr] >= 0], rr[emb_pos[rr] >= 0]
                    if len(qr) == 0 or len(rr) == 0:
                        continue
                    idx, cos = dense_top(emb[emb_pos[qr]], EmbRows(emb, emb_pos[rr]), args.k)
                else:
                    idx, cos = search(qr, rr, mz, it, args.k)
                ref_key = keys[rr]
                frames.append(molecule_analogs(keys[qr], idx, cos, ref_key, args.n_analogs))
            ana = pd.concat(frames).sort_values(["molecule_id", "cos"], ascending=[True, False])
            ana = ana.groupby(["molecule_id", "key"], as_index=False)["cos"].max()
            ana = ana.sort_values(["molecule_id", "cos"], ascending=[True, False]).groupby("molecule_id").head(args.n_analogs)
            log.info("%s/%s analogs: %d molecules, median best cos %.3f (%.0fs)", name, scenario,
                     ana["molecule_id"].nunique(), ana.groupby("molecule_id")["cos"].max().median(), time.time() - start)
            t = pd.read_parquet(RESULTS / f"table_{name}_{scenario}.parquet", columns=["molecule_id", "ik14", "part", "row", "lib_key"])
            sid = structure_ids(t).to_numpy().astype(str)
            pos = np.minimum(np.searchsorted(cand_keys, sid), len(cand_keys) - 1)
            if not (cand_keys[pos] == sid).all():
                raise ValueError(f"{name}: candidate fingerprints are stale; rerun build_candidate_fps.py")
            t["fp"] = pos
            by_mol = {m: g for m, g in ana.groupby("molecule_id")}
            out = []
            for mol, g in t.groupby("molecule_id", sort=False):
                a = by_mol.get(mol)
                a = a[a["key"].isin(fp_row.index)] if a is not None else None
                cand_bits = np.unpackbits(cand_fp[g["fp"].to_numpy()], axis=1)[:, :N_BITS]
                if a is None or a.empty:
                    tmax, tw = analog_scores(cand_bits, np.zeros((0, N_BITS), np.uint8), np.zeros(0))
                    best = np.nan
                else:
                    abits = np.unpackbits(np.asarray(train_fp[fp_row[a["key"]].to_numpy()]), axis=1)[:, :N_BITS]
                    tmax, tw = analog_scores(cand_bits, abits, a["cos"].to_numpy())
                    best = float(a["cos"].max())
                out.append(pd.DataFrame({"molecule_id": mol, "ik14": g["ik14"].to_numpy(), f"{prefix}_max": tmax,
                                         f"{prefix}_w": tw, f"{prefix}_cos": np.float32(best)}))
            res = pd.concat(out, ignore_index=True)
            res.to_parquet(RESULTS / f"{out_name}_{name}_{scenario}.parquet")
            log.info("%s/%s: %d rows written (%.0fs)", name, scenario, len(res), time.time() - start)


if __name__ == "__main__":
    main()
