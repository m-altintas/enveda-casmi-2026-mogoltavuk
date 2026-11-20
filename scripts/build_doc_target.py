"""Documentation profile of a class-2 proxy: COCONUT structures in PubChem with no training spectrum.

Restricted to the test's neutral-mass range. Writes data/interim/doc_target.npz (lsid, lpmid),
the target population for casmi.docweight.
"""

import logging

import numpy as np
import pandas as pd

from casmi.data import ROOT

log = logging.getLogger(__name__)
PRIOR = ROOT / "data" / "external" / "pubchem_prior"
MASS_RANGE = (157.0, 1159.0)  # visible-test neutral masses (task facts)
COCONUT = 1


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rows = np.flatnonzero((np.load(PRIOR / "pc_np.npy") & COCONUT) > 0)
    train = set(pd.read_parquet(ROOT / "build" / "kaggle_dataset" / "structures.parquet",
                                columns=["inchikey14"])["inchikey14"].dropna().astype(str))
    ik = np.load(PRIOR / "pc_ik14.npy", mmap_mode="r")[rows].astype(str)
    rows = rows[~np.isin(ik, list(train))]
    mass = np.load(PRIOR / "casmi26-pubchem-tier" / "pc_mass.npy", mmap_mode="r")[rows]
    rows = rows[(mass >= MASS_RANGE[0]) & (mass <= MASS_RANGE[1])]
    lsid = np.load(PRIOR / "pc_lsid.npy", mmap_mode="r")[rows].astype(np.float32)
    lpmid = np.load(PRIOR / "pc_lpmid.npy", mmap_mode="r")[rows].astype(np.float32)
    out = ROOT / "data" / "interim" / "doc_target.npz"
    np.savez(out, lsid=lsid, lpmid=lpmid)
    log.info("%s: %d structures, PubMed-free %.3f, median lsid %.2f", out, len(rows), (lpmid == 0).mean(),
             np.median(lsid))


if __name__ == "__main__":
    main()
