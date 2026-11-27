"""Can class-3 answers be generated from spectral analogs? (E11, de novo channel feasibility)

Class 3 (not in PubChem) cannot be retrieved, only generated. This measures the simplest generator:
take each molecule's best analog structures (binned cosine over the S2 reference library, so the
answer's own spectra are never searched), apply one or two common substituent edits (methylation,
demethylation, hydroxylation, glycosylation, ...), and keep the products whose monoisotopic mass is
within --ppm of the answer's. The answer is excluded from the analog list, as it would be for a
class-3 molecule.

Reports per split: the share of molecules whose answer is generated (recall), and the number of
products in the mass window (the list a ranker would have to order). Writes
results/eval_analog_generation_<split>.parquet (one row per molecule).
"""

import argparse
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

sys.path.insert(0, str(Path(__file__).parent))
from build_analog_features import search  # noqa: E402

from casmi.analogs import molecule_analogs  # noqa: E402
import casmi.generate as G  # noqa: E402
from casmi.generate import generate, key14  # noqa: E402
from casmi.data import PEAKS_INT, PEAKS_MZ, ROOT, load_train_meta  # noqa: E402
from casmi.splits import KEY, Split  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
EXTRA_EDITS = {
    "O-sulfate": "[OX2H1:1][#6:2]>>[#6:2][O:1]S(=O)(=O)O",
    "O-glucuronide": "[OX2H1:1][#6:2]>>[#6:2][O:1]C1OC(C(=O)O)C(O)C(O)C1O",
    "O-galloyl": "[OX2H1:1][#6:2]>>[#6:2][O:1]C(=O)c1cc(O)c(O)c(O)c1",
    "O-coumaroyl": "[OX2H1:1][#6:2]>>[#6:2][O:1]C(=O)C=Cc1ccc(O)cc1",
    "O-caffeoyl": "[OX2H1:1][#6:2]>>[#6:2][O:1]C(=O)C=Cc1ccc(O)c(O)c1",
    "O-malonyl": "[OX2H1:1][#6:2]>>[#6:2][O:1]C(=O)CC(=O)O",
    "hydration": "[C:1]=[C:2]>>[C:1](O)[C:2]",
    "epoxide": "[C:1]=[C:2]>>[C:1]1O[C:2]1",
    "N-oxide": "[NX3;H0;!$(NC=O);!$(N-a):1]>>[N+:1][O-]",
    "methylenedioxy": "[c:1]([OX2H1])[c:2][OX2H1]>>[c:1]1OCO[c:2]1",
    "C-methyl": "[cH:1]>>[c:1]C",
}
def one(args) -> dict:
    mol, truth_smiles, parents, ppm, depth = args
    tm = Chem.MolFromSmiles(truth_smiles)
    target, truth = Descriptors.ExactMolWt(tm), key14(tm)
    start = time.time()
    found = generate(parents, target, ppm, depth)
    return {"molecule_id": mol, "n_parents": len(parents), "n_products": len(found),
            "hit": truth in found, "hit_depth": found[truth][0] if truth in found else -1,
            "seconds": time.time() - start, "truth_key": truth,
            "keys": list(found), "smiles": [v[1] for v in found.values()], "depths": [v[0] for v in found.values()]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="np_examples")
    ap.add_argument("--n-analogs", type=int, default=10)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--limit", type=int, default=0, help="first N molecules only (timing)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--extra-edits", action="store_true", help="also try EXTRA_EDITS (forked workers inherit them)")
    args = ap.parse_args()
    if args.extra_edits:
        G.RXN.update({k: AllChem.ReactionFromSmarts(v) for k, v in EXTRA_EDITS.items()})
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    meta = load_train_meta()
    mz, it = np.load(PEAKS_MZ, mmap_mode="r"), np.load(PEAKS_INT, mmap_mode="r")
    keys = meta[KEY].to_numpy()
    mode = meta["ionization_mode"].astype(str).to_numpy()
    smiles_of = meta.drop_duplicates(KEY).set_index(KEY)["normalized_smiles"]
    split = Split.load(ROOT / "data" / "splits" / f"{args.split}.npz")
    q_rows = np.sort(split.query_rows)
    ref_rows = split.reference_rows(meta, "S2")
    ref_rows = ref_rows[pd.notna(keys[ref_rows])]
    frames = []
    for m in np.unique(mode[q_rows]):
        qr, rr = q_rows[mode[q_rows] == m], ref_rows[mode[ref_rows] == m]
        idx, cos = search(qr, rr, mz, it, 20)
        frames.append(molecule_analogs(keys[qr], idx, cos, keys[rr], args.n_analogs))
    ana = pd.concat(frames).groupby(["molecule_id", "key"], as_index=False)["cos"].max()
    ana = ana.sort_values(["molecule_id", "cos"], ascending=[True, False]).groupby("molecule_id").head(args.n_analogs)
    log.info("analogs: %d molecules, median best cos %.3f", ana["molecule_id"].nunique(),
             ana.groupby("molecule_id")["cos"].max().median())
    truth = split.truth
    jobs = []
    for mol, g in ana.groupby("molecule_id"):
        if mol not in truth:
            continue
        parents = [smiles_of[k] for k in g["key"] if k in smiles_of.index and k != mol]
        jobs.append((mol, truth[mol], parents, args.ppm, args.depth))
    if args.limit:
        jobs = jobs[:args.limit]
    with ProcessPoolExecutor(args.workers) as ex:
        res = pd.DataFrame(list(ex.map(one, jobs, chunksize=1)))
    res = res.merge(ana.groupby("molecule_id")["cos"].max().rename("best_cos"), on="molecule_id", how="left")
    res.to_parquet(RESULTS / f"eval_analog_generation_{args.split}_d{args.depth}_n{args.n_analogs}{'_x' if args.extra_edits else ''}.parquet")
    log.info("%s: %d molecules, recall %.3f (depth 0 %d, 1 %d, 2 %d), median products %.0f, p90 %.0f, mean %.1fs/mol",
             args.split, len(res), res["hit"].mean(), (res["hit_depth"] == 0).sum(), (res["hit_depth"] == 1).sum(),
             (res["hit_depth"] == 2).sum(), res["n_products"].median(), res["n_products"].quantile(0.9), res["seconds"].mean())
    for lo, hi in ((0, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 1.01)):
        m = (res["best_cos"] >= lo) & (res["best_cos"] < hi)
        log.info("  best analog cos [%.2f, %.2f): n %d, recall %.3f", lo, hi, m.sum(), res.loc[m, "hit"].mean())


if __name__ == "__main__":
    main()
