"""Gate test: an MLP from frozen DreaMS embeddings to the multifp target, scored like `tani`.

Trains on positive train spectra outside the np_examples and holdout_2000_s0 query structures (as
train_fpmodel.py), 2% of the remaining structures held out by key for early stopping. Scores the
CV candidate tables with the continuous Tanimoto to the mean predicted bits per molecule, and
compares standalone MRR@25 with the fold-out spectrum models (`tani`, `tani2` of
results/cands_<ref>_<split>.parquet) and with a per-molecule z-score sum, on molecules that have
at least one positive DreaMS query. Writes results/cands_dreamsfp_<split>.parquet (molecule, ik14,
dfp) and results/eval_dreams_fp.json.
"""

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from build_candidate_fps import structure_ids
from casmi.data import INTERIM_DIR, ROOT, load_train_meta
from casmi.fingerprints import tanimoto_to_probs
from casmi.fusion import expected_ranks, mrr_from_ranks
from casmi.splits import KEY, Split

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
SPLITS = ROOT / "data" / "splits"
DREAMS = INTERIM_DIR / "dreams"
NAMES = ("np_examples", "holdout_2000_s0")
SHIFTS = torch.arange(7, -1, -1, dtype=torch.uint8)


def unpack(packed: torch.Tensor) -> torch.Tensor:
    bits = (packed[:, :, None] >> SHIFTS.to(packed.device)) & 1
    return bits.reshape(packed.shape[0], -1).float()


class EmbToFP(nn.Module):
    def __init__(self, n_out: int, hidden: int = 2048, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1024, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def soft_tanimoto(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    inter = (p * y).sum(1)
    return inter / (p.sum(1) + y.sum(1) - inter).clamp(min=1e-6)


def train_rows(meta: pd.DataFrame, rows: np.ndarray, finite: np.ndarray, fp_row: pd.Series):
    """Positions into the embedding rows usable for training, and their target rows."""
    excluded = set()
    for name in NAMES:
        excluded |= Split.load(SPLITS / f"{name}.npz").query_keys
    key = meta[KEY].to_numpy()[rows]
    ok = finite & pd.notna(key) & ~pd.Series(key).isin(excluded).to_numpy() & pd.Series(key).isin(fp_row.index).to_numpy()
    pos = np.flatnonzero(ok)
    return pos, fp_row.loc[key[pos]].to_numpy(), key[pos]


def fit(emb: torch.Tensor, tgt: torch.Tensor, pos: np.ndarray, trow: np.ndarray, keys: np.ndarray,
        args, dev) -> nn.Module:
    rng = np.random.default_rng(0)
    uk = np.unique(keys)
    val_keys = set(rng.choice(uk, size=len(uk) // 50, replace=False))
    is_val = pd.Series(keys).isin(val_keys).to_numpy()
    tr, va = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    cnt = pd.Series(keys[tr]).map(pd.Series(keys[tr]).value_counts()).to_numpy()
    prob = 1 / np.sqrt(cnt)
    prob /= prob.sum()
    model = EmbToFP(tgt.shape[1] * 8, args.hidden).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = len(tr) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps)

    def batch(i: np.ndarray):
        x = emb[torch.from_numpy(pos[i])].to(dev, non_blocking=True).float()
        y = unpack(tgt[torch.from_numpy(trow[i])].to(dev))
        return x, y

    best, best_state, start = -1.0, None, time.time()
    for ep in range(args.epochs):
        model.train()
        order = rng.choice(tr, size=steps * args.batch, replace=True, p=prob)
        for s in range(steps):
            x, y = batch(order[s * args.batch:(s + 1) * args.batch])
            loss = F.binary_cross_entropy_with_logits(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            tani = torch.cat([soft_tanimoto(torch.sigmoid(model(x)), y).cpu()
                              for x, y in (batch(va[s:s + 8192]) for s in range(0, len(va), 8192))]).mean().item()
        log.info("epoch %d loss %.4f val soft-tanimoto %.4f (%.1f min)", ep, loss.item(), tani, (time.time() - start) / 60)
        if tani > best:
            best, best_state = tani, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.eval()


def molecule_probs(model: nn.Module, emb: torch.Tensor, meta: pd.DataFrame, rows: np.ndarray,
                   finite: np.ndarray, split: Split, dev) -> pd.DataFrame:
    """Mean predicted bit probabilities per query molecule (positive spectra with an embedding)."""
    q = np.sort(split.query_rows)
    p = np.minimum(np.searchsorted(rows, q), len(rows) - 1)
    has = (rows[p] == q) & finite[p]
    with torch.no_grad():
        x = emb[torch.from_numpy(p[has])].to(dev).float()
        probs = torch.cat([torch.sigmoid(model(x[s:s + 4096])).cpu() for s in range(0, len(x), 4096)]).numpy()
    return pd.DataFrame(probs, index=meta[KEY].to_numpy()[q[has]]).groupby(level=0).mean()


def zsum(t: pd.DataFrame, cols: list[str]) -> np.ndarray:
    g = t.groupby("molecule_id")
    return sum(((t[c] - g[c].transform("mean")) / g[c].transform("std").replace(0, 1)).fillna(0).to_numpy()
               for c in cols)


def evaluate(name: str, probs: pd.DataFrame, ref: str) -> dict:
    keys = np.load(RESULTS / f"candfp_{name}_keys.npy")
    packed = np.load(RESULTS / f"candmfp_{name}.npy", mmap_mode="r")
    sc = pd.read_parquet(RESULTS / f"cands_{ref}_{name}.parquet").rename(columns={"molecule": "molecule_id"})
    out, res = [], {}
    for scen in ("S1", "S2"):
        t = pd.read_parquet(RESULTS / f"table_{name}_{scen}.parquet", columns=["molecule_id", "ik14", "hit", "lib_key", "part", "row"])
        t = t.assign(sid=structure_ids(t)).drop_duplicates(["molecule_id", "ik14"])
        t = t[t["molecule_id"].isin(probs.index)].sort_values("molecule_id", kind="stable").reset_index(drop=True)
        sid = t["sid"].to_numpy().astype(str)
        fr = np.minimum(np.searchsorted(keys, sid), len(keys) - 1)
        if not (keys[fr] == sid).all():
            raise ValueError(f"{name}: candidate fingerprints are stale")
        dfp = np.empty(len(t), np.float32)
        for mol, idx in t.groupby("molecule_id", sort=False).indices.items():
            bits = np.unpackbits(packed[fr[idx]], axis=1)
            dfp[idx] = tanimoto_to_probs(probs.loc[mol].to_numpy(np.float32), bits)
        t["dfp"] = dfp
        t = t.merge(sc[["molecule_id", "ik14", "tani", "tani2"]], on=["molecule_id", "ik14"], how="left")
        n = t["molecule_id"].nunique()
        mol, hit = t["molecule_id"].to_numpy(), t["hit"].to_numpy()
        rr = {}
        for label, score in {"dfp": t["dfp"].to_numpy(), "tani": t["tani"].fillna(0).to_numpy(),
                             "tani2": t["tani2"].fillna(0).to_numpy(), "tani+tani2": zsum(t, ["tani", "tani2"]),
                             "tani+tani2+dfp": zsum(t, ["tani", "tani2", "dfp"])}.items():
            r = expected_ranks(mol, score, hit)
            rr[label] = r
            res[f"{scen}_{label}"] = mrr_from_ranks(r, n)
        a = np.where(rr["dfp"] <= 25, 1 / rr["dfp"], 0)
        b = np.where(rr["tani2"] <= 25, 1 / rr["tani2"], 0)
        res[f"{scen}_rr_corr_dfp_tani2"] = float(np.corrcoef(a, b)[0, 1])
        res[f"{scen}_n"] = n
        log.info("%s %s (n=%d): %s", name, scen, n, {k[3:]: round(v, 4) for k, v in res.items() if k.startswith(scen)})
        out.append(t[["molecule_id", "ik14", "dfp"]])
    pd.concat(out).drop_duplicates(["molecule_id", "ik14"]).rename(columns={"molecule_id": "molecule"}).to_parquet(
        RESULTS / f"cands_dreamsfp_{name}.parquet", index=False)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--ref", default="mfpfo_fpnetabo2", help="fold-out spectrum-model scores to compare with")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = load_train_meta()
    rows = np.load(DREAMS / "train_pos_rows.npy")
    emb_np = np.load(DREAMS / "train_pos_emb.npy")
    finite = np.isfinite(emb_np).all(1)
    emb = torch.from_numpy(emb_np)
    fp_keys = pd.read_parquet(INTERIM_DIR / "train_fp_keys.parquet")
    fp_row = pd.Series(np.arange(len(fp_keys)), index=fp_keys["ik14c"])
    tgt = torch.from_numpy(np.load(INTERIM_DIR / "train_mfp.npy"))
    pos, trow, keys = train_rows(meta, rows, finite, fp_row)
    log.info("%d training spectra, %d structures, target %d bits", len(pos), len(np.unique(keys)), tgt.shape[1] * 8)
    model = fit(emb, tgt, pos, trow, keys, args, dev)
    torch.save({"state": model.state_dict(), "hidden": args.hidden}, ROOT / "models" / "dreamsfp_v1.pt")
    report = {"args": vars(args)}
    for name in NAMES:
        probs = molecule_probs(model, emb, meta, rows, finite, Split.load(SPLITS / f"{name}.npz"), dev)
        report[name] = evaluate(name, probs, args.ref)
    (RESULTS / "eval_dreams_fp.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
