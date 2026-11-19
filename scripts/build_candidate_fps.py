"""Morgan fingerprints of every structure in the CV candidate tables (model independent).

Structures are keyed `pc:<row>`, `delta_pc:<row>`, `growth_pc:<row>` (PubChem rows) or
`lib:<ik14c>` (library-only structures). Writes results/candfp_<split>_keys.npy (unicode) and
results/candfp_<split>.npy (packed bits, row-aligned).
"""

import logging
import os
import sys

import numpy as np
import pandas as pd

from casmi.data import CANONICAL_KEYS, ROOT
from casmi.fingerprints import morgan_packed
from casmi.pubchem import CandidateDB

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
PRIOR_DIR = ROOT / "data" / "external" / "pubchem_prior"


def structure_ids(t: pd.DataFrame) -> pd.Series:
    pc = t["part"].astype(str) + ":" + t["row"].astype("Int64").astype(str)
    return pc.where(t["part"].notna(), "lib:" + t["lib_key"].astype(str))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    db = CandidateDB.open(PRIOR_DIR)
    parts = {p.name: p for p in db.parts}
    lib_smiles = pd.read_parquet(CANONICAL_KEYS).drop_duplicates("ik14c").set_index("ik14c")["normalized_smiles"]
    jobs = max(1, (os.cpu_count() or 2) - 2)
    for name in sys.argv[1:] or ("np_examples", "holdout_2000_s0"):
        ids = pd.concat([structure_ids(pd.read_parquet(RESULTS / f"table_{name}_{s}.parquet")) for s in ("S1", "S2")])
        ids = np.unique(ids.to_numpy().astype(str))
        smiles = []
        for sid in ids:
            src, key = sid.split(":", 1)
            smiles.append(lib_smiles.get(key) if src == "lib" else parts[src].smiles_of([int(key)])[0])
        log.info("%s: %d structures, decoding done", name, len(ids))
        packed = morgan_packed(smiles, n_jobs=jobs)
        del smiles
        log.info("%s: empty fingerprints %d", name, int((packed.sum(1) == 0).sum()))
        np.save(RESULTS / f"candfp_{name}_keys.npy", ids)
        np.save(RESULTS / f"candfp_{name}.npy", packed)


if __name__ == "__main__":
    main()
