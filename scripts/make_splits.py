"""Build the validation splits and save them to data/splits/."""

import argparse
import logging

from casmi.data import ROOT, load_train_meta
from casmi.splits import KEY, make_holdout_split, make_np_split

log = logging.getLogger(__name__)
OUT = ROOT / "data" / "splits"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    OUT.mkdir(parents=True, exist_ok=True)
    meta = load_train_meta()
    log.info("dataset keys differing from metric keys: %d", (meta["inchikey14"] != meta[KEY]).sum())
    for split in (make_np_split(meta), make_holdout_split(meta, args.holdout_size, args.seed)):
        split.save(OUT / f"{split.name}.npz")
        queries = meta.iloc[split.query_rows]
        log.info("%s: %d molecules, %d spectra", split.name, len(split.truth), len(queries))
        log.info("  query libs: %s", queries["ingest_lib"].value_counts()[lambda s: s > 0].to_dict())
        # S3 shares the S2 spectral reference; it differs only in the candidate databases.
        for scenario in ("S1", "S2"):
            n_ref = len(split.reference_rows(meta, scenario))
            log.info("  %s reference: %s rows (%s withheld)", scenario, f"{n_ref:,}", f"{len(meta) - n_ref:,}")


if __name__ == "__main__":
    main()
