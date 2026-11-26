"""Cost of inserting one generated candidate at slot k into the deployed list (E11).

For in-window molecules (classes 1-2), an extra row at slot k pushes every answer at rank >= k down
by one (RR 1/r -> 1/(r+1)); at rank 25 it falls off. Scored with the refit calibration on the v14
fused order. Gain side: a class-3 hit at slot k earns 1/k on the zero share. Prints the break-even
generator precision per slot.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from refit_calibration import RESULTS, fused_rr, predict  # noqa: E402
from cv_docweight import HOLD  # noqa: E402

from casmi.calibration import documentation_level, tilt_weights  # noqa: E402
from casmi.data import ROOT  # noqa: E402
from casmi.splits import Split  # noqa: E402

ids = np.array(sorted(Split.load(ROOT / "data" / "splits" / f"{HOLD}.npz").truth))
recall = pd.read_parquet(RESULTS / f"pubchem_recall_{HOLD}.parquet").set_index("molecule")
out = ~recall["hit_10.0"].reindex(ids).fillna(False).to_numpy().astype(bool)
x = documentation_level(recall["rank_sid_pmid_10.0"].where(recall["hit_10.0"]).reindex(ids).to_numpy())
f = next(f for f in json.loads((RESULTS / "refit_calibration.json").read_text())["fits"] if f["s1"] == 0.2 and len(f["fit_on"]) == 7)
w = tilt_weights(x, f["beta"])
a = fused_rr(ids, 0.5, 0.5)
base = predict(a, w, out, 0.2, f["alpha"], f["zero"])


def pushed(r: np.ndarray, k: int) -> np.ndarray:
    rank = np.where(r > 0, 1 / np.maximum(r, 1e-9), np.inf)
    new = np.where(rank >= k, rank + 1, rank)
    return np.where(new <= 25, 1 / new, 0.0)


print(f"v14 refit-calibrated {base:.4f}; zero share {f['zero']}")
for k in (1, 2, 3, 5, 10, 20):
    b = predict((pushed(a[0], k), pushed(a[1], k)), w, out, 0.2, f["alpha"], f["zero"])
    loss = base - b
    print(f"slot {k:2d}: loss {loss:.4f}; break-even class-3 hit rate {loss / (f['zero'] / k):.3f} "
          f"(gain per 10% class-3 hit rate +{0.1 * f['zero'] / k:.4f})")
