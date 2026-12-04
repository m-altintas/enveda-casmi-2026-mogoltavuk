"""Replacement for megayak's sim_rank_rows_nofp.npz in the public frozen core (prize-eligible variant).

Our Engine 2 second-ranker rows (Xours, built without FPNet logits like the core's own ranker) from
results/e2rows_<split>.npz (scripts/build_engine2_rows.py), written in the core's format: X, Y, S
(0 = class-1 sim, 1 = class-2 sim), G (query group = molecule x scenario), Q (index into `sets`),
blocks, sets. engine.fit_rankers reads X, Y, S and blocks.

    python scripts/build_e2rows_dataset.py build/kaggle_e2rows_lib7 --slug casmi-mogoltavuk-e2rows-lib7 \
        --splits np_examples lib_gnps lib_riken lib_mona lib_msdial lib_massbank lib_pluskal_ms2 --no-mass

--no-mass drops our `mass` block (3 columns) so the rows match megayak's four blocks (base, libx, anapol, fragx).
--answered-only keeps only groups whose candidates include the answer, as in megayak's rows (one positive each).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from casmi.data import ROOT
from casmi.engine2.rows import BLOCKS

RESULTS = ROOT / "results"
BASE_WIDTH = 31  # blk_base width (pv.rank_features); blk_mass follows with 3 columns


def load_rows(splits: list[str], answered_only: bool) -> dict[str, np.ndarray]:
    parts, g0 = [], 0
    for q, name in enumerate(splits):
        z = np.load(RESULTS / f"e2rows_{name}.npz", allow_pickle=True)
        groups = np.char.add(z["mol"].astype(str), np.char.add("|", z["S"].astype(str)))
        _, g = np.unique(groups, return_inverse=True)
        keep = np.ones(len(g), bool)
        if answered_only:
            keep = np.isin(g, np.unique(g[z["Y"].astype(bool)]))
        _, g = np.unique(g[keep], return_inverse=True)
        parts.append({"X": z["Xours"][keep], "Y": z["Y"][keep], "S": z["S"][keep], "G": g + g0,
                      "Q": np.full(keep.sum(), q)})
        g0 += g.max() + 1
        print(f"{name}: {keep.sum()} rows, {g.max() + 1} groups, {int(z['Y'][keep].sum())} positives")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--no-mass", action="store_true")
    ap.add_argument("--answered-only", action="store_true")
    a = ap.parse_args()
    r = load_rows(a.splits, a.answered_only)
    blocks, X = list(BLOCKS), r["X"].astype(np.float32)
    if a.no_mass:
        X = np.delete(X, range(BASE_WIDTH, BASE_WIDTH + 3), axis=1)
        blocks.remove("mass")
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(a.out / "sim_rank_rows_nofp.npz", X=X, Y=r["Y"].astype(np.int8), S=r["S"].astype(np.int8),
             G=r["G"].astype(np.int32), Q=r["Q"].astype(np.int8), blocks=np.array(blocks), sets=np.array(a.splits))
    meta = {"title": a.slug, "id": f"maltintas/{a.slug}", "licenses": [{"name": "CC-BY-NC-SA-4.0"}]}
    (a.out / "dataset-metadata.json").write_text(json.dumps(meta))
    print(f"{len(X)} rows x {X.shape[1]} features, {r['G'].max() + 1} groups, blocks {blocks}")


if __name__ == "__main__":
    main()
