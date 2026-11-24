"""Test-like validation for spectrum models: rank of the answer among real PubChem candidates.

The isomer validation inside train_contrastive.py (random held-out training structures against
same-mass training structures) rewards learning the large synthetic libraries and did not predict
pipeline gains (docs/reports/2026-11-22-peak-transformer.md). This module scores a model the way
the pipeline uses it: per CV molecule, the mean spectrum outputs over its query spectra against
every candidate of its S2 candidate table, by embedding (`emb`), by predicted-fingerprint
Tanimoto (`tani`) and by `lsum`, the sum of the mean fingerprint logits over the candidate's set
bits (equal, up to a candidate-independent constant, to the Bernoulli log-likelihood of the
candidate fingerprint; the scoring rule of the public FPNet). The metric is the MRR of the answer over molecules whose answer is among the
candidates (ties count half).

`within_formula=True` keeps only the candidates of the answer's formula, keyed by the candidate's
mass error rounded to 0.01 ppm (same formula, same exact mass; checked against RDKit formulas:
1.7% of keys mix two formulas, none splits one). The set is named `<name>_wf`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch



@dataclass(frozen=True)
class CandidateSet:
    """One CV split: query rows, and per molecule a block of packed candidate fingerprints."""

    name: str
    query_rows: np.ndarray  # train rows of the query spectra, sorted
    query_mol: np.ndarray  # molecule id of each query row
    mols: np.ndarray  # molecule ids with an answer among the candidates, sorted
    offsets: np.ndarray  # (len(mols) + 1,) block boundaries into `packed`
    packed: np.ndarray  # (n_cand, n_bits / 8) uint8
    answer: np.ndarray  # (len(mols),) index of the answer inside its block


def answer_rank(scores: np.ndarray, answer: int) -> float:
    """1-based rank of scores[answer]; tied candidates share the mean rank."""
    s = scores[answer]
    return 1.0 + float(np.sum(scores > s)) + 0.5 * float(np.sum(scores == s) - 1)


FORMULA_PPM_DECIMALS = 2


def same_formula_mask(molecule_id: np.ndarray, mass_err_ppm: np.ndarray, hit: np.ndarray) -> np.ndarray:
    """Rows whose rounded mass error equals the answer's in the same molecule."""
    import pandas as pd

    key = np.round(np.asarray(mass_err_ppm, dtype=np.float64), FORMULA_PPM_DECIMALS)
    d = pd.DataFrame({"m": molecule_id, "k": key, "h": np.asarray(hit, bool)})
    answer_key = d[d["h"]].groupby("m")["k"].first()
    return (d["m"].map(answer_key) == d["k"]).to_numpy()


def load_candidate_set(name: str, results, splits_dir, max_mols: int | None = None, seed: int = 0,
                       within_formula: bool = False, fp_kind: str = "morgan") -> CandidateSet:
    """Build a CandidateSet from results/table_<name>_S2.parquet and results/candfp_<name>*.npy.

    fp_kind "mfp" reads the casmi.multifp bits (results/candmfp_<name>.npy, same key order)."""
    import pandas as pd

    from casmi.splits import KEY, Split

    t = pd.read_parquet(results / f"table_{name}_S2.parquet", columns=["molecule_id", "ik14", "hit", "part", "row", "lib_key", "mass_err_ppm"])
    pc = t["part"].astype(str) + ":" + t["row"].astype("Int64").astype(str)
    t = t.assign(sid=pc.where(t["part"].notna(), "lib:" + t["lib_key"].astype(str)).astype(str))
    t = t.drop_duplicates(["molecule_id", "ik14"]).sort_values("molecule_id", kind="stable")
    if within_formula:
        t = t[same_formula_mask(t["molecule_id"].to_numpy(), t["mass_err_ppm"].to_numpy(), t["hit"].to_numpy())]
    with_answer = t.groupby("molecule_id")["hit"].any()
    mols = np.array(sorted(with_answer[with_answer].index))
    if max_mols and len(mols) > max_mols:
        mols = np.sort(np.random.default_rng(seed).choice(mols, max_mols, replace=False))
    t = t[t["molecule_id"].isin(set(mols))]
    keys = np.load(results / f"candfp_{name}_keys.npy")
    fp_row = np.minimum(np.searchsorted(keys, t["sid"].to_numpy()), len(keys) - 1)
    if not (keys[fp_row] == t["sid"].to_numpy()).all():
        raise ValueError(f"{name}: candidate fingerprints are stale; rerun build_candidate_fps.py")
    prefix = {"morgan": "candfp", "mfp": "candmfp"}[fp_kind]
    packed = np.ascontiguousarray(np.load(results / f"{prefix}_{name}.npy", mmap_mode="r")[np.sort(fp_row)])
    order = np.argsort(fp_row, kind="stable")
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    packed = packed[inv]  # back to table order
    sizes = t.groupby("molecule_id", sort=True).size().reindex(mols).to_numpy()
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    hit = t["hit"].to_numpy().astype(bool)
    answer = np.array([int(np.flatnonzero(hit[offsets[i]:offsets[i + 1]])[0]) for i in range(len(mols))])
    split = Split.load(splits_dir / f"{name}.npz")
    from casmi.data import load_train_meta

    meta = load_train_meta()
    rows = np.sort(split.query_rows)
    qmol = meta[KEY].to_numpy()[rows]
    keep = np.isin(qmol, mols)
    return CandidateSet(f"{name}_wf" if within_formula else name, rows[keep], qmol[keep], mols, offsets, packed, answer)


@torch.no_grad()
def evaluate(cs: CandidateSet, model: torch.nn.Module, senc: torch.nn.Module,
             inputs: Callable[[np.ndarray], tuple], device: torch.device, chunk: int = 1024) -> dict[str, float]:
    """MRR (and top-1) of the answer by `emb` and `tani`. `inputs(rows)` returns the model input
    tuple for train rows, as in train_contrastive.py."""
    from casmi.contrastive import molecule_outputs

    was_training = model.training, senc.training
    model.eval()
    senc.eval()
    parts_p, parts_e, parts_l = [], [], []
    for s in range(0, len(cs.query_rows), chunk):
        x = inputs(cs.query_rows[s:s + chunk])
        logits, z = model(*x)
        parts_p.append(torch.sigmoid(logits.float()))
        parts_e.append(z.float())
        parts_l.append(logits.float())
    probs, embs, logits_all = torch.cat(parts_p), torch.cat(parts_e), torch.cat(parts_l)
    uniq, inv = np.unique(cs.query_mol, return_inverse=True)
    inv_t = torch.from_numpy(inv).to(device)
    n = torch.bincount(inv_t, minlength=len(uniq)).float()[:, None]
    p_mol = torch.zeros(len(uniq), probs.shape[1], device=device).index_add_(0, inv_t, probs) / n
    l_mol = torch.zeros(len(uniq), logits_all.shape[1], device=device).index_add_(0, inv_t, logits_all) / n
    e_mol = torch.nn.functional.normalize(torch.zeros(len(uniq), embs.shape[1], device=device).index_add_(0, inv_t, embs), dim=1)
    pos = {m: i for i, m in enumerate(uniq)}
    rr = {"emb": [], "tani": [], "lsum": []}
    for i, mol in enumerate(cs.mols):
        if mol not in pos:
            continue
        j = pos[mol]
        packed = torch.from_numpy(cs.packed[cs.offsets[i]:cs.offsets[i + 1]]).to(device)
        bits = _unpack(packed)
        emb = (senc(bits) @ e_mol[j]).cpu().numpy()
        inter = bits @ p_mol[j]
        tani = (inter / (p_mol[j].sum() + bits.sum(1) - inter).clamp(min=1e-9)).cpu().numpy()
        lsum = (bits @ l_mol[j]).cpu().numpy()
        for key, sc in (("emb", emb), ("tani", tani), ("lsum", lsum)):
            rr[key].append(1.0 / answer_rank(sc, cs.answer[i]))
    if was_training[0]:
        model.train()
    if was_training[1]:
        senc.train()
    out = {}
    for key, v in rr.items():
        v = np.asarray(v)
        out[f"{cs.name}_{key}_mrr"] = float(v.mean()) if len(v) else float("nan")
        out[f"{cs.name}_{key}_top1"] = float((v == 1.0).mean()) if len(v) else float("nan")
    return out


def _unpack(packed: torch.Tensor) -> torch.Tensor:
    """(n, B) uint8 -> (n, 8B) float32 bits, MSB first like np.unpackbits (any fingerprint kind)."""
    shifts = torch.arange(7, -1, -1, device=packed.device, dtype=torch.uint8)
    return ((packed[:, :, None] >> shifts) & 1).reshape(len(packed), -1).float()
