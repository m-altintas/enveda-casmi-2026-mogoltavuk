"""Ranker training rows of the simulation shards (gap-closing plan item 3), precomputed per shard.

Loads each shard's S1/S2 candidate tables with the spectrum model's scores and the analog features
(train_ranker.load, so per-molecule features see every candidate), then keeps only the subsampled
training rows (train_ranker.training_frame). Writes results/trainframe_<model>_<split>.parquet,
read by cv_docweight.py --extra-train.
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from train_ranker import frame_path, load, training_frame  # noqa: E402

from casmi.data import ROOT  # noqa: E402

log = logging.getLogger(__name__)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--entropy", action="store_true", help="join the entropy features (writes trainframe_<model>_ent_<split>)")
    ap.add_argument("--danalogs", action="store_true", help="join the DreaMS analog features (adds _dana to the name)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for name in args.splits:
        tables = {(name, s): load(name, s, args.model, analogs=True, entropy=args.entropy, danalogs=args.danalogs)
                  for s in ("S1", "S2")}
        tr = training_frame(tables, name)
        tr.to_parquet(frame_path(args.model, name, args.entropy, args.danalogs), index=False)
        log.info("%s: %d training rows, %d molecules with the answer", name, len(tr), tr["molecule_id"].nunique())


if __name__ == "__main__":
    main()
