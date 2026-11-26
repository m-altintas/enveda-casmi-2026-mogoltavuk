"""Rank generated class-3 candidates by FPNet f·z (E11, follows eval_analog_generation.py).

For each molecule, the generated products are scored with the cached FPNet logits
(results/fpnetz_<model>_<split>.npz) as f·z over the FPNet target bits, and the answer's rank among
the products is reported. A generated candidate is useful only if the answer is near the top of
this short list, since it will be inserted at a few slots of the final 25.
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from casmi.abo.fingerprints import selected_packed  # noqa: E402
from casmi.data import ROOT  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gen", default="eval_analog_generation_np_examples_d2_n10.parquet")
    ap.add_argument("--z", default="fpnetz_fpnetabo2_np_examples.npz")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    g = pd.read_parquet(RESULTS / args.gen)
    zf = np.load(RESULTS / args.z)
    z = dict(zip(zf["keys"], zf["z"]))
    bits = np.load(ROOT / "data" / "external" / "abo-v2-pool" / "fp_bits.npy")
    rows = []
    for r in g.itertuples():
        keys, smiles = list(r.keys), list(r.smiles)
        if not keys or r.molecule_id not in z:
            rows.append({"molecule_id": r.molecule_id, "n": len(keys), "rank": np.nan})
            continue
        fb = np.unpackbits(selected_packed(smiles, bits), axis=1)[:, :len(bits)].astype(np.float32)
        score = fb @ z[r.molecule_id].astype(np.float32)
        order = np.argsort(-score, kind="stable")
        ranked = [keys[i] for i in order]
        rank = ranked.index(r.truth_key) + 1 if r.truth_key in ranked else np.nan
        rows.append({"molecule_id": r.molecule_id, "n": len(keys), "rank": rank, "top_score": float(score.max())})
    t = pd.DataFrame(rows)
    hit = t["rank"].notna()
    log.info("%d molecules; answer generated %d (%.3f); answer rank 1: %d, <=3: %d, <=5: %d; median list %d",
             len(t), hit.sum(), hit.mean(), (t["rank"] == 1).sum(), (t["rank"] <= 3).sum(), (t["rank"] <= 5).sum(),
             t["n"].median())
    for k in (1, 2, 3, 5):
        log.info("  insert top-%d products at slots 3.. : class-3 RR if all were class 3 = %.3f", k,
                 float(np.where(t["rank"] <= k, 1.0 / (2 + t["rank"]), 0.0).mean()))
    t.to_parquet(RESULTS / args.gen.replace("eval_analog_generation", "eval_generated_ranking"))


if __name__ == "__main__":
    main()
