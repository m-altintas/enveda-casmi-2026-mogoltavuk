"""Prize arm without prvsiyan's `rank_train.npz` influence: Engine 2 order from our ranker only.

The frozen 0.465 core (FROZEN_B64 inside v66ag code cell 5, pinned by FROZEN_SHA256) blends prvsiyan's ranker
(fit on rank_train.npz, whose FP-logit caches have no bound producer) with ours at w_pv 0.88:
    bl = E.blend_scores(S['pv'], S['ours'], 0.88)
blend_scores also adds 1e-6 * a as a tie-break, so w_pv 0 alone would still let pv break ties. This arm replaces the
line with blend_scores(S['ours'], S['ours'], 0.0): our ranks, our tie-break. The pv ranker is still fit (unused).
The frozen notebook is re-pinned (new FROZEN_B64 / FROZEN_SHA256) and cell 5's payload hash updated.

    python scripts/build_wpv0_arm.py build/kernel_pub531pg build/kernel_pub531pgw pub531pgw
"""

import argparse
import base64
import hashlib
import json
import lzma
import re
from pathlib import Path

PAYLOAD_RE = re.compile(r"b85decode\('([^']+)'\)")
HASH_RE = re.compile(r"(_v66ag_hash\.sha256\(_v66ag_body\)\.hexdigest\(\) == ')([0-9a-f]{64})(')")
TARGET = "bl = E.blend_scores("


def repin_frozen(body: str) -> tuple[str, str, str]:
    """Patch the frozen notebook inside cell 5's body; returns (new body, old sha, new sha)."""
    b64 = re.search(r"FROZEN_B64 = '([^']+)'", body).group(1)
    old_sha = re.search(r"FROZEN_SHA256 = '([0-9a-f]{64})'", body).group(1)
    raw = base64.b64decode(b64)
    if hashlib.sha256(raw).hexdigest() != old_sha:
        raise ValueError("FROZEN_B64 does not match FROZEN_SHA256")
    txt = raw.decode("utf-8")
    if txt.count(TARGET) != 1:
        raise ValueError("target line not unique")
    j = txt.index(TARGET)
    end = txt.index("0.88)", j) + len("0.88)")
    seg = txt[j:end]
    if "'pv" not in seg or "'ours" not in seg:
        raise ValueError(f"unexpected target segment {seg!r}")
    new_seg = seg.replace("pv", "ours", 1).replace("0.88)", "0.0)")
    new_raw = (txt[:j] + new_seg + txt[end:]).encode("utf-8")
    json.loads(new_raw)                                     # still a valid notebook
    new_sha = hashlib.sha256(new_raw).hexdigest()
    new_b64 = base64.b64encode(new_raw).decode("ascii")
    body = body.replace(b64, new_b64, 1).replace(old_sha, new_sha)
    return body, old_sha, new_sha


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src_dir", type=Path)
    ap.add_argument("dst_dir", type=Path)
    ap.add_argument("name")
    a = ap.parse_args()
    meta = json.loads((a.src_dir / "kernel-metadata.json").read_text())
    nb = json.loads((a.src_dir / meta["code_file"]).read_text())
    hits = [c for c in nb["cells"] if c["cell_type"] == "code" and "FROZEN_B64" in "".join(c["source"])[:2000]
            or (c["cell_type"] == "code" and "Upstream V66AG code cell 5," in "".join(c["source"])[:200])]
    if len(hits) != 1:
        raise ValueError(f"expected one cell 5, found {len(hits)}")
    src = "".join(hits[0]["source"])
    pl = PAYLOAD_RE.findall(src)
    if len(pl) != 1:
        raise ValueError("expected one payload in cell 5")
    body = lzma.decompress(base64.b85decode(pl[0]))
    hm = HASH_RE.search(src)
    if hm is None or hashlib.sha256(body).hexdigest() != hm.group(2):
        raise ValueError("cell 5 payload hash mismatch")
    new_body, old_sha, new_sha = repin_frozen(body.decode("utf-8"))
    nb_bytes = new_body.encode("utf-8")
    new_pl = base64.b85encode(lzma.compress(nb_bytes)).decode("ascii")
    src = src.replace(pl[0], new_pl, 1)
    src = HASH_RE.sub(lambda m: m.group(1) + hashlib.sha256(nb_bytes).hexdigest() + m.group(3), src, count=1)
    hits[0]["source"] = src
    a.dst_dir.mkdir(parents=True, exist_ok=True)
    meta.update(id=f"maltintas/casmi-mogoltavuk-{a.name}", title=f"casmi-mogoltavuk-{a.name}", code_file=f"{a.name}.ipynb")
    (a.dst_dir / meta["code_file"]).write_text(json.dumps(nb, indent=1))
    (a.dst_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(a.name, "frozen", old_sha[:12], "->", new_sha[:12])


if __name__ == "__main__":
    main()
