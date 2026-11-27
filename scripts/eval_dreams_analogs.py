"""Feasibility check: do DreaMS embeddings find better structural analogs than binned cosine?

Positive mode only (DreaMS data format A accepts charge +1 only). Query molecules come from a
split's S2 scenario (all spectra of the query keys withheld); the reference set is a fixed random
sample of the S2 reference rows, shared by both methods so the comparison is paired.

Per molecule, each method keeps the top-k reference spectra per query spectrum and the n best
analog structures (best score over the molecule's spectra). Metrics against the answer's Morgan
bits: best Tanimoto over the n analogs (`tmax`) and the top-1 analog's Tanimoto (`t1`).

Steps:
  prep  (casmi-2026 env): writes the query and reference peak arrays for DreaMS
  embed (casmi-2026-dreams env): scripts/embed_dreams.py on the prep file
  eval  (casmi-2026 env): binned-cosine search + DreaMS cosine search, paired comparison
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_analog_features import search  # noqa: E402

from casmi.analogs import molecule_analogs  # noqa: E402
from casmi.data import INTERIM_DIR, PEAKS_INT, PEAKS_MZ, ROOT, load_train_meta  # noqa: E402
from casmi.fingerprints import N_BITS  # noqa: E402
from casmi.splits import KEY, Split  # noqa: E402


def select_rows(meta: pd.DataFrame, split_name: str, n_mol: int, n_ref: int, seed: int, ref_from: Path | None = None):
    split = Split.load(ROOT / "data" / "splits" / f"{split_name}.npz")
    keys = meta[KEY].to_numpy()
    pos = meta["ionization_mode"].astype(str).to_numpy() == "positive"
    q_rows = np.sort(split.query_rows)
    q_rows = q_rows[pos[q_rows]]
    rng = np.random.default_rng(seed)
    mols = np.unique(keys[q_rows])
    mols = rng.choice(mols, min(n_mol, len(mols)), replace=False)
    q_rows = q_rows[np.isin(keys[q_rows], mols)]
    ref_rows = split.reference_rows(meta, "S2")
    ref_rows = ref_rows[pos[ref_rows] & pd.notna(keys[ref_rows])]
    if ref_from is not None:
        old = np.load(ref_from / "ref.npz")["rows"]
        return q_rows, old[np.isin(old, ref_rows)]
    ref_rows = np.sort(rng.choice(ref_rows, min(n_ref, len(ref_rows)), replace=False))
    return q_rows, ref_rows


def reuse_refs(ref_from: Path, ref_rows: np.ndarray, work: Path) -> None:
    """Copy the earlier run's reference peaks and embeddings, restricted to `ref_rows`."""
    z = np.load(ref_from / "ref.npz")
    keep = np.isin(z["rows"], ref_rows)
    np.savez(work / "ref.npz", **{k: z[k][keep] for k in ("rows", "mz", "it", "prec")})
    np.save(work / "ref_emb.npy", np.load(ref_from / "ref_emb.npy")[keep])


def tanimoto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    inter = (a[None, :] & b).sum(1)
    union = (a[None, :] | b).sum(1)
    return inter / np.maximum(union, 1)


def score_analogs(ana: pd.DataFrame, fp_row: pd.Series, train_fp) -> pd.DataFrame:
    out = []
    for mol, g in ana.groupby("molecule_id", sort=False):
        g = g[g["key"].isin(fp_row.index)]
        if mol not in fp_row.index or g.empty:
            continue
        ans = np.unpackbits(np.asarray(train_fp[fp_row[mol]]))[:N_BITS].astype(bool)
        bits = np.unpackbits(np.asarray(train_fp[fp_row[g["key"]].to_numpy()]), axis=1)[:, :N_BITS].astype(bool)
        t = tanimoto(ans, bits)
        out.append((mol, float(t.max()), float(t[0])))
    return pd.DataFrame(out, columns=["molecule_id", "tmax", "t1"]).set_index("molecule_id")


def dreams_search(q_emb: np.ndarray, r_emb: np.ndarray, k: int):
    """Top-k reference rows by DreaMS cosine. Rows with a non-finite embedding (spectra DreaMS
    cannot encode, e.g. too few peaks) never match: such references score -1, such queries get
    idx -1 (no analogs)."""
    q_bad = ~np.isfinite(q_emb).all(1)
    r_bad = ~np.isfinite(r_emb).all(1)
    q = np.where(q_bad[:, None], 0, q_emb)
    r = np.where(r_bad[:, None], 0, r_emb)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    r = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)
    print(f"non-finite embeddings: {q_bad.sum()} queries, {r_bad.sum()} references", flush=True)
    idx, cos = [], []
    for a in range(0, len(q), 2000):
        s = q[a:a + 2000] @ r.T
        s[:, r_bad] = -1.0
        part = np.argpartition(-s, k - 1, axis=1)[:, :k]
        ps = np.take_along_axis(s, part, 1)
        order = np.argsort(-ps, axis=1)
        idx.append(np.take_along_axis(part, order, 1))
        cos.append(np.take_along_axis(ps, order, 1))
    idx, cos = np.concatenate(idx), np.concatenate(cos).astype(np.float32)
    idx[q_bad] = -1
    cos[q_bad] = 0.0
    return idx, cos


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=("prep", "eval"))
    ap.add_argument("--split", default="holdout_2000_s0")
    ap.add_argument("--n-mol", type=int, default=500)
    ap.add_argument("--n-ref", type=int, default=300_000)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--n-analogs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--ref-from", type=Path, help="reuse an earlier work dir's references and embeddings, "
                    "keeping only rows that are S2 references for this split (prep then embeds queries only)")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    meta = load_train_meta()
    q_rows, ref_rows = select_rows(meta, a.split, a.n_mol, a.n_ref, a.seed, a.ref_from)
    print(f"queries {len(q_rows)} spectra, reference {len(ref_rows)} spectra", flush=True)
    mz = np.load(PEAKS_MZ, mmap_mode="r")
    it = np.load(PEAKS_INT, mmap_mode="r")
    prec = meta["precursor_mz"].to_numpy(np.float64)
    if a.step == "prep":
        if a.ref_from is not None:
            reuse_refs(a.ref_from, ref_rows, a.work)
        for name, rows in (("query", q_rows),) + ((("ref", ref_rows),) if a.ref_from is None else ()):
            np.savez(a.work / f"{name}.npz", rows=rows, mz=np.asarray(mz[rows]), it=np.asarray(it[rows]), prec=prec[rows])
        return

    keys = meta[KEY].to_numpy()
    fp_keys = pd.read_parquet(INTERIM_DIR / "train_fp_keys.parquet")
    fp_row = pd.Series(np.arange(len(fp_keys)), index=fp_keys["ik14c"])
    train_fp = np.load(INTERIM_DIR / "train_fp.npy", mmap_mode="r")
    ref_key = keys[ref_rows]
    cache = a.work / "binned_top.npz"
    if cache.exists():
        z = np.load(cache)
        idx_b, cos_b = z["idx"], z["cos"]
    else:
        idx_b, cos_b = search(q_rows, ref_rows, mz, it, a.k)
        np.savez(cache, idx=idx_b, cos=cos_b)
    ana_b = molecule_analogs(keys[q_rows], idx_b, cos_b, ref_key, a.n_analogs)
    q_emb = np.load(a.work / "query_emb.npy").astype(np.float32)
    r_emb = np.load(a.work / "ref_emb.npy").astype(np.float32)
    idx_d, cos_d = dreams_search(q_emb, r_emb, a.k)
    ana_d = molecule_analogs(keys[q_rows], idx_d, cos_d, ref_key, a.n_analogs)
    res = score_analogs(ana_b, fp_row, train_fp).join(score_analogs(ana_d, fp_row, train_fp), lsuffix="_bin", rsuffix="_dreams", how="inner")
    res.to_csv(a.work / "dreams_analogs.csv")
    rng = np.random.default_rng(0)
    for m in ("tmax", "t1"):
        d = (res[f"{m}_dreams"] - res[f"{m}_bin"]).to_numpy()
        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        print(f"{m}: binned {res[f'{m}_bin'].mean():.4f}  dreams {res[f'{m}_dreams'].mean():.4f}  "
              f"diff {d.mean():+.4f} CI [{np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}]  n {len(d)}")
    for thr in (0.4, 0.6, 0.8):
        print(f"share tmax >= {thr}: binned {(res['tmax_bin'] >= thr).mean():.3f}  dreams {(res['tmax_dreams'] >= thr).mean():.3f}")


if __name__ == "__main__":
    main()
