"""Build a Kaggle kernel = a public base notebook + our overlay cell (kaggle/overlay_cell.py) as its last cell.

    python scripts/build_overlay_kernel.py BASE_DIR OUT_DIR SLUG [--w 0.5] [--lock1]

BASE_DIR holds the base notebook (.ipynb) and its kernel-metadata.json; the output kernel is private,
id maltintas/SLUG, with our code dataset attached.
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE_DATASET = "maltintas/casmi-mogoltavuk-overlay"  # one tar: loose files would win the core's glob lookups


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("slug")
    ap.add_argument("--w", type=float, default=0.5)
    ap.add_argument("--lock1", action="store_true")
    a = ap.parse_args()

    (nb_path,) = list(a.base.glob("*.ipynb"))
    nb = json.loads(nb_path.read_text())
    cell = (ROOT / "kaggle/overlay_cell.py").read_text()
    cell = cell.replace("OURS_W = 0.5", f"OURS_W = {a.w}").replace("OURS_LOCK1 = False", f"OURS_LOCK1 = {a.lock1}")
    src = (
        f"OURS_OVERLAY_SRC = {(ROOT / 'src/casmi/overlay.py').read_text()!r}\n"
        f"OURS_RUNNER_SRC = {(ROOT / 'kaggle/overlay_runner.py').read_text()!r}\n" + cell
    )
    nb["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                        "source": src.splitlines(keepends=True)})
    a.out.mkdir(parents=True, exist_ok=True)
    code_file = f"{a.slug}.ipynb"
    (a.out / code_file).write_text(json.dumps(nb, indent=1))
    meta = json.loads((a.base / "kernel-metadata.json").read_text())
    meta.update(id=f"maltintas/{a.slug}", title=a.slug, code_file=code_file, is_private=True, enable_internet=False)
    meta.pop("id_no", None)
    if CODE_DATASET not in meta["dataset_sources"]:
        meta["dataset_sources"].append(CODE_DATASET)
    (a.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {a.out / code_file} ({len(nb['cells'])} cells), w {a.w}, lock1 {a.lock1}")


if __name__ == "__main__":
    main()
