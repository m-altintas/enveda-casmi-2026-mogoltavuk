"""Bank of same-formula PubChem negatives for contrastive training (run in the casmi-2026 env).

For every training structure (row of data/interim/train_fp.npy) draws up to --k PubChem tier
structures within --ppm of its mass (in practice the same formula), from the --top best
documented in that window: the isomers the ranker actually meets near the top of a test list.
Excluded: the structure's own key, every CV query key (np_examples, holdout_2000_s0) and any
candidate whose Morgan fingerprint equals the structure's (tautomers and other variants of the
same molecule). Structures of the CV splits get no negatives.

Writes data/interim/isomer_bank.npy (n_fp_rows, k, N_BITS/8) uint8 and isomer_bank_valid.npy
(n_fp_rows, k) bool.

--fp-kind mfp writes isomer_bank_mfp.npy / isomer_bank_mfp_valid.npy (casmi.multifp bits, compared with
train_mfp.npy). The negatives can be split into two runs: --smiles-out writes (owner, smiles) and stops;
--smiles-in skips the PubChem draw and fingerprints that file (e.g. on a many-core pod).
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from train_fpmodel import SPLITS  # noqa: E402

from casmi.contrastive import pick_negatives  # noqa: E402
from casmi.data import INTERIM_DIR, ROOT, STRUCTURE_MASS, load_train_meta  # noqa: E402
from casmi.fingerprints import morgan_packed  # noqa: E402
from casmi.pubchem import CandidateDB  # noqa: E402
from casmi.splits import KEY, Split  # noqa: E402

log = logging.getLogger(__name__)
PRIOR_DIR = ROOT / "data" / "external" / "pubchem_prior"


def structure_masses(fp_keys: np.ndarray) -> np.ndarray:
    meta = load_train_meta()
    smiles_mass = pd.read_parquet(STRUCTURE_MASS).set_index("normalized_smiles")["mass"]
    key_mass = meta.drop_duplicates(KEY).set_index(KEY)["normalized_smiles"].map(smiles_mass)
    return key_mass.reindex(fp_keys).to_numpy(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--top", type=int, default=200)
    ap.add_argument("--ppm", type=float, default=1.0)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fp-kind", choices=("morgan", "mfp"), default="morgan")
    ap.add_argument("--smiles-out", type=Path, help="write the drawn negatives (owner, smiles) here and stop")
    ap.add_argument("--smiles-in", type=Path, help="fingerprint negatives from a --smiles-out file")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(args.seed)
    fp_keys = pd.read_parquet(INTERIM_DIR / "train_fp_keys.parquet")["ik14c"].to_numpy().astype(str)
    train_fp = np.load(INTERIM_DIR / {"morgan": "train_fp.npy", "mfp": "train_mfp.npy"}[args.fp_kind], mmap_mode="r")
    if args.smiles_in:
        neg = pd.read_parquet(args.smiles_in)
        write_bank(neg["owner"].to_numpy(np.int64), neg["smiles"].tolist(), train_fp, len(fp_keys), args)
        return
    cv_keys: set[str] = set()
    for name in ("np_examples", "holdout_2000_s0"):
        cv_keys |= Split.load(SPLITS / f"{name}.npz").query_keys
    mass = structure_masses(fp_keys)
    pc = CandidateDB.open(PRIOR_DIR, parts=("pc",)).parts[0]

    owner, smiles = [], []
    start = time.time()
    for i, (key, m) in enumerate(zip(fp_keys, mass)):
        if key in cv_keys or not np.isfinite(m):
            continue
        rows = pc.rows(m * (1 - args.ppm * 1e-6), m * (1 + args.ppm * 1e-6))
        if len(rows) == 0:
            continue
        pick = pick_negatives(np.asarray(pc.ik14[rows]).astype(str), np.asarray(pc.lsid[rows]),
                              cv_keys | {key}, args.k, args.top, rng)
        owner.extend([i] * len(pick))
        smiles.extend(pc.smiles_of(rows[pick]))
        if (i + 1) % 50000 == 0:
            log.info("%d/%d structures, %d negatives, %.0fs", i + 1, len(fp_keys), len(smiles), time.time() - start)
    log.info("%d negatives for %d structures", len(smiles), len(set(owner)))
    if args.smiles_out:
        pd.DataFrame({"owner": np.asarray(owner, np.int64), "smiles": smiles}).to_parquet(args.smiles_out)
        log.info("wrote %s", args.smiles_out)
        return
    write_bank(np.asarray(owner, dtype=np.int64), smiles, train_fp, len(fp_keys), args)


def write_bank(owner_arr: np.ndarray, smiles: list, train_fp: np.ndarray, n_rows: int, args) -> None:
    log.info("fingerprinting %d negatives (%s)", len(smiles), args.fp_kind)
    if args.fp_kind == "mfp":
        from casmi.multifp import selected_packed

        packed = selected_packed(smiles, np.load(INTERIM_DIR / "mfp_bits.npy"), n_jobs=args.jobs)
        packed = np.pad(packed, ((0, 0), (0, train_fp.shape[1] - packed.shape[1])))  # train_mfp's padded width
    else:
        packed = morgan_packed(smiles, n_jobs=args.jobs)
    ok = packed.any(axis=1) & ~(packed == train_fp[owner_arr]).all(axis=1)  # parsed, and not the same molecule
    log.info("dropped %d unparsable or identical-fingerprint negatives", int((~ok).sum()))
    owner_arr, packed = owner_arr[ok], packed[ok]

    bank = np.zeros((n_rows, args.k, packed.shape[1]), dtype=np.uint8)
    valid = np.zeros((n_rows, args.k), dtype=bool)
    slot = pd.Series(owner_arr).groupby(owner_arr).cumcount().to_numpy()
    bank[owner_arr, slot] = packed
    valid[owner_arr, slot] = True
    stem = "isomer_bank" if args.fp_kind == "morgan" else "isomer_bank_mfp"
    np.save(INTERIM_DIR / f"{stem}.npy", bank)
    np.save(INTERIM_DIR / f"{stem}_valid.npy", valid)
    per = valid.sum(1)
    log.info("wrote bank %s; structures with negatives %d, median per structure %d", bank.shape,
             int((per > 0).sum()), int(np.median(per[per > 0])))


if __name__ == "__main__":
    main()
