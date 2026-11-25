"""FPNet scores for every row of the CV candidate tables, in the layout of score_candidates_dual.py.

Molecule logits follow the public engine (`casmi/engine.py: model_logits`): z = 0.5 * (mean of the per-spectrum
logits + mean of the per-polarity merged-spectrum logits), averaged over the given checkpoints. Per candidate:
`emb` = f.z (the FPNet ranking score) and `tani` = continuous Tanimoto between sigmoid(z) and the candidate bits.

Spectra come from the abo spec cache, whose rows are aligned with train.parquet (checked at start).
Candidate bits come from results/candabo_<split>.npy (build_candidate_fps.py --abo).
Writes results/cands_<name>_<split>.parquet (molecule, ik14, tani, emb).

Example:
    python scripts/score_candidates_fpnet.py --models fpnet_abo_s7 fpnet_abo_s8 --name fpnetabo2 \
        --splits np_examples holdout_2000_s0
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from build_candidate_fps import structure_ids  # noqa: E402

from casmi.abo import fpnet  # noqa: E402
from casmi.abo.spectra import merge_spectra  # noqa: E402
from casmi.data import ROOT, load_train_meta  # noqa: E402
from casmi.fingerprints import tanimoto_to_probs  # noqa: E402
from casmi.splits import KEY, Split  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
CACHE = ROOT / "data" / "external" / "abo-train"


class SpecCache:
    """Peaks and spectrum metadata of the abo cache, row-aligned with train.parquet."""

    def __init__(self, n_train_rows: int, train_prec: np.ndarray) -> None:
        self.off = np.load(CACHE / "spec_off.npy")
        self.mz = np.load(CACHE / "spec_mz.npy", mmap_mode="r")
        self.it = np.load(CACHE / "spec_it.npy", mmap_mode="r")
        m = pd.read_parquet(CACHE / "spec_meta.parquet", columns=["precursor_mz", "adduct_ix", "mode", "ce_mean", "ce_n"])
        if len(m) != n_train_rows or not np.allclose(m["precursor_mz"].to_numpy(), train_prec):
            raise ValueError("abo spec cache is not row-aligned with train.parquet")
        self.prec = m["precursor_mz"].to_numpy(np.float64)
        self.adduct = m["adduct_ix"].to_numpy(np.int64)
        self.mode = m["mode"].to_numpy(np.int64)
        self.ce = m["ce_mean"].to_numpy(np.float64)
        self.ce_n = m["ce_n"].to_numpy(np.int64)

    def peaks(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(self.mz[self.off[i] : self.off[i + 1]]), np.asarray(self.it[self.off[i] : self.off[i + 1]])

    def items(self, rows: np.ndarray) -> tuple[list[dict], list[dict]]:
        """Single-spectrum items and one merged item per polarity (engine.model_logits)."""
        single = []
        for i in rows:
            mz, it = self.peaks(i)
            pm, pi = fpnet.prep_peaks(mz, it, self.prec[i])
            ce_ok = not np.isnan(self.ce[i])
            single.append(dict(mz=pm, it=pi, prec=float(self.prec[i]), adduct_ix=int(self.adduct[i]),
                               ce=float(self.ce[i]) if ce_ok else 0.0, ce_known=1.0 if ce_ok else 0.0,
                               n_merged=min(max(1, int(self.ce_n[i])), 8), mode=float(self.mode[i])))
        merged = []
        for md in (1, -1):
            grp = rows[self.mode[rows] == md]
            if len(grp) == 0:
                continue
            mm, ii = merge_spectra([self.peaks(i) for i in grp])
            prec = float(np.median(self.prec[grp]))
            pm, pi = fpnet.prep_peaks(mm, ii, prec)
            ces = self.ce[grp][~np.isnan(self.ce[grp])]
            ad = np.bincount(self.adduct[grp]).argmax()
            merged.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=int(ad),
                               ce=float(ces.mean()) if len(ces) else 0.0, ce_known=1.0 if len(ces) else 0.0,
                               n_merged=min(int(np.maximum(1, self.ce_n[grp]).sum()), 8), mode=float(md)))
        return single, merged


def molecule_logits(bank: fpnet.ModelBank, cache: SpecCache, mol_rows: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = {}
    for mol, rows in mol_rows.items():
        single, merged = cache.items(rows)
        zs = bank.logits(single).mean(0)
        zm = bank.logits(merged).mean(0)
        out[mol] = 0.5 * (zs + zm)
    return out


def score_split(name: str, z: dict[str, np.ndarray], nbits: int) -> pd.DataFrame:
    keys = np.load(RESULTS / f"candfp_{name}_keys.npy")
    packed = np.load(RESULTS / f"candabo_{name}.npy", mmap_mode="r")
    if len(packed) != len(keys) or packed.shape[1] != (nbits + 7) // 8:
        raise ValueError(f"{name}: candabo shape {packed.shape} does not fit {len(keys)} keys / {nbits} bits")
    t = pd.concat([pd.read_parquet(RESULTS / f"table_{name}_{s}.parquet") for s in ("S1", "S2")])
    t = t.assign(sid=structure_ids(t)).drop_duplicates(["molecule_id", "ik14"])
    sid = t["sid"].to_numpy().astype(str)
    t["fp_row"] = np.minimum(np.searchsorted(keys, sid), len(keys) - 1)
    if not (keys[t["fp_row"].to_numpy()] == sid).all():
        raise ValueError(f"{name}: candidate fingerprints are stale; rerun build_candidate_fps.py")
    out = []
    for mol, g in t.groupby("molecule_id", sort=True):
        bits = np.unpackbits(np.asarray(packed[g["fp_row"].to_numpy()]), axis=1)[:, :nbits].astype(np.float32)
        zm = z[mol].astype(np.float32)
        probs = 1.0 / (1.0 + np.exp(-np.clip(zm, -30, 30)))
        out.append(pd.DataFrame({"molecule": mol, "ik14": g["ik14"].to_numpy(),
                                 "tani": tanimoto_to_probs(probs, bits), "emb": bits @ zm}))
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", required=True, help="checkpoint stems in models/")
    ap.add_argument("--name", required=True, help="output tag: results/cands_<name>_<split>.parquet")
    ap.add_argument("--splits", nargs="+", default=["np_examples", "holdout_2000_s0"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bank = fpnet.ModelBank([str(ROOT / "models" / f"{m}.pt") for m in args.models], dev)
    meta = load_train_meta()
    cache = SpecCache(len(meta), meta["precursor_mz"].to_numpy())
    for name in args.splits:
        rows = Split.load(ROOT / "data" / "splits" / f"{name}.npz").query_rows
        keys = meta[KEY].to_numpy()[rows]
        mol_rows = {k: rows[keys == k] for k in np.unique(keys)}
        z = molecule_logits(bank, cache, mol_rows)
        log.info("%s: logits for %d molecules", name, len(z))
        res = score_split(name, z, bank.nbits)
        res.to_parquet(RESULTS / f"cands_{args.name}_{name}.parquet")
        log.info("%s: %d rows scored", name, len(res))


if __name__ == "__main__":
    main()
