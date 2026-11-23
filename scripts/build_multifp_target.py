"""Multi-fingerprint target for every train structure (plan item 1.1).

Rows follow data/interim/train_fp_keys.parquet. Computes the raw casmi.multifp bits, reports how many
columns survive each minimum frequency, keeps the columns with frequency in [--min-freq, --max-freq],
and measures isomer resolution: the share of structures in multi-structure formula groups whose
fingerprint equals another structure's in the same group (lower is better), for the new target and
the current 2048-bit Morgan.

Writes data/interim/mfp_freq.npy (raw column frequencies), mfp_bits.npy (selected column indices),
train_mfp.npy (packed selected bits, row-aligned) and results/mfp_target.json.
"""

import argparse
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from casmi.data import INTERIM_DIR, ROOT
from casmi.multifp import N_RAW, full_bits

log = logging.getLogger(__name__)
CHUNK = 5000


def _work(smiles: list[str]) -> tuple[np.ndarray, list[str | None]]:
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    forms = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        forms.append(CalcMolFormula(mol) if mol is not None else None)
    return np.packbits(full_bits(smiles), axis=1), forms


def unresolved_share(packed: np.ndarray, formula: pd.Series) -> float:
    """Share of structures in formula groups of size >= 2 that share their exact fingerprint."""
    fp = pd.Series([r.tobytes() for r in packed], index=formula.index)
    d = pd.DataFrame({"f": formula, "fp": fp}).dropna()
    d = d[d.groupby("f")["fp"].transform("size") > 1]
    dup = d.groupby(["f", "fp"])["fp"].transform("size") > 1
    return float(dup.mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-freq", type=float, default=1e-4)
    ap.add_argument("--max-freq", type=float, default=1.0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    keys = pd.read_parquet(INTERIM_DIR / "train_fp_keys.parquet")
    smiles = keys["smiles"].tolist()
    parts = [smiles[i : i + CHUNK] for i in range(0, len(smiles), CHUNK)]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as ex:
        res = list(ex.map(_work, parts))
    raw = np.concatenate([r[0] for r in res])
    formula = pd.Series([f for r in res for f in r[1]])
    log.info("%d structures, %d empty", len(raw), int((raw.sum(axis=1) == 0).sum()))

    counts = np.zeros(N_RAW, dtype=np.int64)
    for i in range(0, len(raw), 50000):
        counts += np.unpackbits(raw[i : i + 50000], axis=1)[:, :N_RAW].sum(axis=0, dtype=np.int64)
    freq = counts / len(raw)
    survive = {str(t): int(((freq >= t) & (freq <= args.max_freq)).sum()) for t in (0.0, 1e-5, 1e-4, 3e-4, 1e-3, 1e-2)}
    log.info("columns kept per min freq: %s", survive)

    idx = np.flatnonzero((freq >= args.min_freq) & (freq <= args.max_freq))
    sel = np.concatenate([np.packbits(np.unpackbits(raw[i : i + 50000], axis=1)[:, idx], axis=1)
                          for i in range(0, len(raw), 50000)])
    morgan = np.load(INTERIM_DIR / "train_fp.npy")
    report = {
        "structures": len(raw), "raw_columns": N_RAW, "min_freq": args.min_freq, "max_freq": args.max_freq,
        "selected_columns": int(len(idx)), "columns_per_min_freq": survive,
        "mean_on_bits_selected": float(np.unpackbits(sel[:20000], axis=1).sum(axis=1).mean()),
        "isomer_unresolved_share": {"multifp_raw": unresolved_share(raw, formula),
                                    "multifp_selected": unresolved_share(sel, formula),
                                    "morgan2048": unresolved_share(morgan, formula)},
        "structures_in_multi_formula_groups": int(formula.map(formula.value_counts()).gt(1).sum()),
    }
    log.info("%s", json.dumps(report))
    np.save(INTERIM_DIR / "mfp_freq.npy", freq)
    np.save(INTERIM_DIR / "mfp_bits.npy", idx)
    np.save(INTERIM_DIR / "train_mfp.npy", sel)
    (ROOT / "results" / "mfp_target.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
