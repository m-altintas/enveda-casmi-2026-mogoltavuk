"""Class-3 candidates generated from spectral analogs.

A class-3 answer is in no database, so it can only be proposed. The query's closest library spectra
usually belong to related structures; one or two common substituent edits of those structures
(methylation, hydroxylation, glycosylation, ...) at the query's neutral mass give a short list of
plausible new structures. On np_examples (S2 references, answer excluded) this generates the answer
for 34% of molecules, with a median of 7 products in the 10 ppm window (scripts/eval_analog_generation.py).
"""

from __future__ import annotations

import time

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors

RDLogger.DisableLog("rdApp.*")
HEX = "C1OC(CO)C(O)C(O)C1O"
EDITS = {
    "O-methyl": "[OX2H1:1][#6:2]>>[#6:2][O:1]C",
    "N-methyl": "[NX3;H1,H2;!$(NC=O):1]>>[N:1]C",
    "O-demethyl": "[#6:2][OX2:1][CH3]>>[#6:2][O:1]",
    "N-demethyl": "[N:1][CH3]>>[N:1]",
    "ar-hydroxyl": "[cH:1]>>[c:1]O",
    "al-hydroxyl": "[CX4;H1,H2;!$(C[O,N]):1]>>[C:1]O",
    "dehydroxyl": "[#6:1][OX2H1]>>[#6:1]",
    "reduce-CC": "[C:1]=[C:2]>>[C:1][C:2]",
    "oxidize-CC": "[CX4;H1,H2:1]-[CX4;H1,H2:2]>>[C:1]=[C:2]",
    "keto-to-ol": "[CX3:1]=[OX1]>>[C:1]O",
    "ol-to-keto": "[CX4;H1,H2:1][OX2H1]>>[C:1]=O",
    "O-hexose": f"[OX2H1:1][#6:2]>>[#6:2][O:1]{HEX}",
    "de-hexose": "[#6:2][O:1][C;R1]1[O;R1][C;R1]([CH2][OH])[C;R1]([OH])[C;R1]([OH])[C;R1]1[OH]>>[#6:2][O:1]",
    "O-deoxyhexose": "[OX2H1:1][#6:2]>>[#6:2][O:1]C1OC(C)C(O)C(O)C1O",
    "O-pentose": "[OX2H1:1][#6:2]>>[#6:2][O:1]C1OCC(O)C(O)C1O",
    "O-acetyl": "[OX2H1:1][#6:2]>>[#6:2][O:1]C(C)=O",
    "de-acetyl": "[#6:2][O:1]C(=O)[CH3]>>[#6:2][O:1]",
    "O-prenyl": "[OX2H1:1][#6:2]>>[#6:2][O:1]CC=C(C)C",
    "C-prenyl": "[cH:1]>>[c:1]CC=C(C)C",
}
RXN = {k: AllChem.ReactionFromSmarts(v) for k, v in EDITS.items()}
MAX_PER_STEP = 300  # products per (parent, edit)
MAX_FRONTIER = 4000  # intermediates kept for the second edit
FAR_DA = 400.0  # intermediates further than this from the target are dropped


def key14(m: Chem.Mol) -> str | None:
    try:
        return Chem.MolToInchiKey(m)[:14] or None
    except Exception:  # noqa: BLE001 - RDKit raises several types on odd molecules
        return None


def apply(m: Chem.Mol, name: str) -> list[Chem.Mol]:
    """Every single-site product of one edit, sanitised and canonical."""
    out = []
    for prods in RXN[name].RunReactants((m,), maxProducts=MAX_PER_STEP):
        try:
            p = prods[0]
            Chem.SanitizeMol(p)
            q = Chem.MolFromSmiles(Chem.MolToSmiles(p))
        except Exception:  # noqa: BLE001
            continue
        if q is not None:
            out.append(q)
    return out


def generate(parent_smiles: list[str], target: float, ppm: float = 10.0, depth: int = 2,
             deadline: float = float("inf")) -> dict[str, tuple[int, str]]:
    """Products within `ppm` of the neutral mass `target`: InChIKey14 -> (edit depth, SMILES).

    Depth 0 is a parent at the target mass itself. Stops early (returning what it has) at `deadline`
    (time.time() value)."""
    tol = target * ppm * 1e-6
    found: dict[str, tuple[int, str]] = {}
    frontier = []
    for s in parent_smiles:
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            continue
        frontier.append(m)
        if abs(Descriptors.ExactMolWt(m) - target) <= tol and (k := key14(m)):
            found.setdefault(k, (0, Chem.MolToSmiles(m)))
    for d in range(1, depth + 1):
        nxt, seen = [], set()
        for m in frontier:
            if time.time() > deadline:
                return found
            for name in RXN:
                for p in apply(m, name):
                    smi = Chem.MolToSmiles(p)
                    if smi in seen:
                        continue
                    seen.add(smi)
                    mass = Descriptors.ExactMolWt(p)
                    if abs(mass - target) <= tol and (k := key14(p)):
                        found.setdefault(k, (d, smi))
                    if d < depth and abs(mass - target) < FAR_DA:
                        nxt.append(p)
        frontier = nxt[:MAX_FRONTIER]
    return found


def best_product(found: dict[str, tuple[int, str]], z: np.ndarray, fp_bits: np.ndarray,
                 exclude: set[str]) -> tuple[str, str, float] | None:
    """Highest f·z product (key, SMILES, score) whose key is not in `exclude`, or None."""
    from casmi.abo.fingerprints import selected_packed

    items = [(k, s) for k, (_, s) in found.items() if k not in exclude]
    if not items:
        return None
    bits = np.unpackbits(selected_packed([s for _, s in items], fp_bits), axis=1)[:, : len(fp_bits)]
    score = bits.astype(np.float32) @ np.asarray(z, dtype=np.float32)[: len(fp_bits)]
    i = int(np.argmax(score))
    return items[i][0], items[i][1], float(score[i])


def insert_at(ranked: list[str], smiles: str, slot: int, max_rank: int = 25) -> list[str]:
    """New list with `smiles` at 1-based `slot` (appended if the list is shorter), cut to max_rank."""
    i = min(slot - 1, len(ranked))
    return (ranked[:i] + [smiles] + ranked[i:])[:max_rank]


__all__ = ["EDITS", "best_product", "generate", "insert_at", "key14"]
