"""Kaggle dataset for the novelty gate cell (kaggle/novelty_cell.py): one archive `novelty.pak`.

Holds the code as package casmi_mt (the stack ships its own `casmi`): __init__.py, novelty.py, engine2/, structures.parquet (train SMILES -> metric key)
and results/novelty_train.parquet (the gate's out-of-fold training table from scripts/eval_novelty_gate.py).
A .pak, not a .tar: Kaggle unpacks uploaded .tar files, and loose files can win the stack's shortest-path globs.

    python scripts/build_novelty_dataset.py build/kaggle_novelty
"""

import argparse
import json
import tarfile
from pathlib import Path

from casmi.data import ROOT

FILES = {
    "src/casmi_mt/__init__.py": ROOT / "src/casmi/__init__.py",
    "src/casmi_mt/novelty.py": ROOT / "src/casmi/novelty.py",
    **{f"src/casmi_mt/engine2/{p.name}": p for p in sorted((ROOT / "src/casmi/engine2").iterdir())
       if p.suffix == ".py" or p.name == "NOTICE"},
    "structures.parquet": ROOT / "build/kaggle_dataset_e2/structures.parquet",
    "novelty_train.parquet": ROOT / "results/novelty_train.parquet",
}
SLUG = "casmi-mogoltavuk-novelty"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(a.out / "novelty.pak", "w:gz") as tf:
        for arc, src in FILES.items():
            tf.add(src, arcname=arc)
    (a.out / "dataset-metadata.json").write_text(json.dumps(
        {"title": SLUG, "id": f"maltintas/{SLUG}", "licenses": [{"name": "CC-BY-NC-SA-4.0"}]}))
    print(f"{len(FILES)} files -> {a.out / 'novelty.pak'} ({(a.out / 'novelty.pak').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
