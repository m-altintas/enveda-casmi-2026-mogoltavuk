"""Variant of a public-stack kernel with text edits inside its pinned frozen pipeline (FROZEN_B64).

The frozen 0.465 notebook is embedded base64 in the pinned-sources cell and checked against FROZEN_SHA256 by
the main stage and the P5 tail; both read the one constant, so it is recomputed here.

    python scripts/build_frozen_variant.py BASE_DIR OUT_DIR SLUG --edit OLD NEW [--edit OLD NEW ...] [--dataset owner/slug]

Each OLD must occur exactly once in the frozen notebook's JSON text.
"""

import argparse
import base64
import hashlib
import json
import re
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("slug")
    ap.add_argument("--edit", nargs=2, action="append", default=[], metavar=("OLD", "NEW"))
    ap.add_argument("--dataset", action="append", default=[])
    ap.add_argument("--note", default="")
    a = ap.parse_args()

    (nb_path,) = list(a.base.glob("*.ipynb"))
    nb = json.loads(nb_path.read_text())
    (ci,) = [i for i, c in enumerate(nb["cells"]) if "FROZEN_B64 = " in "".join(c["source"])]
    cell = "".join(nb["cells"][ci]["source"])
    b64 = re.search(r"^FROZEN_B64 = '([A-Za-z0-9+/=]+)'", cell, re.M).group(1)
    sha = re.search(r"^FROZEN_SHA256 = '([0-9a-f]{64})'", cell, re.M).group(1)
    raw = base64.b64decode(b64)
    assert hashlib.sha256(raw).hexdigest() == sha, "base notebook's frozen source does not match its pin"
    text = raw.decode()
    for old, new in a.edit:
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"{old!r} occurs {n} times in the frozen source")
        text = text.replace(old, new)
    raw2 = text.encode()
    json.loads(raw2)  # still a valid notebook
    sha2 = hashlib.sha256(raw2).hexdigest()
    cell = cell.replace(b64, base64.b64encode(raw2).decode()).replace(sha, sha2)
    nb["cells"][ci]["source"] = cell.splitlines(keepends=True)
    if a.note:
        nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "source": [a.note]})

    a.out.mkdir(parents=True, exist_ok=True)
    code_file = f"{a.slug}.ipynb"
    (a.out / code_file).write_text(json.dumps(nb, indent=1))
    meta = json.loads((a.base / "kernel-metadata.json").read_text())
    meta.update(id=f"maltintas/{a.slug}", title=a.slug, code_file=code_file, is_private=True, enable_internet=False)
    meta.pop("id_no", None)
    meta["dataset_sources"] += [d for d in a.dataset if d not in meta["dataset_sources"]]
    (a.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {a.out / code_file}: {len(a.edit)} edits, frozen sha {sha[:12]} -> {sha2[:12]}")


if __name__ == "__main__":
    main()
