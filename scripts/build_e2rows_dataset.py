"""Replacement for megayak's sim_rank_rows_nofp.npz in the public frozen core (prize-eligible variant).

Our Engine 2 second-ranker rows (Xours, built without FPNet logits like the core's own ranker) from
e2train.npz (scripts/build_engine2_rows.py over np_examples, holdout_2000_s0, sim3000_s1_k0-2), written in
the core's format: X, Y, S (0 = class-1 sim, 1 = class-2 sim), G, Q, blocks, sets. engine.fit_rankers reads
X, Y, S and blocks; the engine has every block named here, including `mass`.

    python scripts/build_e2rows_dataset.py build/kaggle_dataset_e2/e2train.npz build/kaggle_e2rows
"""

import json
import sys
from pathlib import Path

import numpy as np

from casmi.engine2.rows import BLOCKS

SETS = ["np_examples", "holdout_2000_s0", "sim3000_s1_k0", "sim3000_s1_k1", "sim3000_s1_k2"]


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    z = np.load(src)
    n = len(z["Y"])
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "sim_rank_rows_nofp.npz", X=z["Xours"].astype(np.float32), Y=z["Y"].astype(np.int8),
             S=z["S"].astype(np.int8), G=np.zeros(n, np.int32), Q=np.zeros(n, np.int8),
             blocks=np.array(BLOCKS), sets=np.array(SETS))
    meta = {"title": "casmi-mogoltavuk-e2rows", "id": "maltintas/casmi-mogoltavuk-e2rows",
            "licenses": [{"name": "CC-BY-NC-SA-4.0"}]}
    (out / "dataset-metadata.json").write_text(json.dumps(meta))
    print(f"{n} rows x {z['Xours'].shape[1]} features, blocks {BLOCKS}")


if __name__ == "__main__":
    main()
