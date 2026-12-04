"""Train the spectrum -> fingerprint MLP without any structure of the CV splits.

Every row whose metric key belongs to the np_examples or holdout_2000_s0 queries is removed,
so the model is fair for scenario S2/S3 on both splits. A further 2% of the remaining
structures is held out by key for monitoring. Molecules with many spectra are down-weighted
(sampling probability ~ 1/sqrt(n_spectra)).

Writes models/<name>.pt and models/<name>.json.
"""

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from casmi.chem import neutral_mass
from casmi.data import INTERIM_DIR, PEAKS_INT, PEAKS_MZ, ROOT, load_train_meta
from casmi.fpmodel import FingerprintMLP, adduct_index, featurize
from casmi.splits import KEY, Split

log = logging.getLogger(__name__)
MODELS = ROOT / "models"
SPLITS = ROOT / "data" / "splits"
SHIFTS = torch.arange(7, -1, -1, dtype=torch.uint8)


def unpack(packed: torch.Tensor) -> torch.Tensor:
    """np.packbits rows (big-endian bit order) -> float bit matrix."""
    bits = (packed[:, :, None] >> SHIFTS.to(packed.device)) & 1
    return bits.reshape(packed.shape[0], -1).float()  # full packed width (2048 Morgan or multifp)


def soft_tanimoto(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    inter = (p * y).sum(1)
    return inter / (p.sum(1) + y.sum(1) - inter).clamp(min=1e-6)


def load_rows(extra_splits: tuple[str, ...] = (), include_cv: bool = False):
    """Train rows outside the CV splits and `extra_splits` (e.g. the item 3 simulation shards).

    include_cv keeps the CV split structures (deployment refit; its CV metrics are then not held out)."""
    meta = load_train_meta()
    fp_keys = pd.read_parquet(INTERIM_DIR / "train_fp_keys.parquet")
    fp_row = pd.Series(np.arange(len(fp_keys)), index=fp_keys["ik14c"])
    excluded = set()
    for name in (() if include_cv else ("np_examples", "holdout_2000_s0")) + tuple(extra_splits):
        excluded |= Split.load(SPLITS / f"{name}.npz").query_keys
    keep = meta[KEY].notna() & ~meta[KEY].isin(excluded)
    rows = np.flatnonzero(keep.to_numpy())
    log.info("rows %d of %d kept (%d split structures excluded)", len(rows), len(meta), len(excluded))
    return meta, rows, fp_row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="fpmlp_v1")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=2048)
    p.add_argument("--max-hours", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta, rows, fp_row = load_rows()
    keys = meta[KEY].to_numpy()[rows]
    uniq = np.unique(keys)
    val_keys = set(rng.choice(uniq, size=len(uniq) // 50, replace=False))
    is_val = np.array([k in val_keys for k in keys])
    tr, va = rows[~is_val], rows[is_val]
    va = rng.choice(va, size=min(len(va), 50000), replace=False)
    log.info("train rows %d, val rows %d", len(tr), len(va))

    adduct = adduct_index(meta["adduct"].astype(str).to_numpy())
    prec = meta["precursor_mz"].to_numpy(np.float32)
    mass = np.array([neutral_mass(a, b) for a, b in zip(prec, meta["adduct"].astype(str))], dtype=np.float32)
    target = fp_row.reindex(meta[KEY]).to_numpy()
    # Whole peak cache on the device: random memmap reads from disk are far too slow.
    mz = torch.from_numpy(np.load(PEAKS_MZ)).to(dev)
    it = torch.from_numpy(np.load(PEAKS_INT).astype(np.float16)).to(dev)
    prec_t, adduct_t, mass_t = (torch.from_numpy(a).to(dev) for a in (prec, adduct, mass))
    target_t = torch.from_numpy(np.nan_to_num(target, nan=-1).astype(np.int64)).to(dev)
    fps = torch.from_numpy(np.load(INTERIM_DIR / "train_fp.npy")).to(dev)

    counts = pd.Series(keys[~is_val]).map(pd.Series(keys[~is_val]).value_counts()).to_numpy()
    prob = 1.0 / np.sqrt(counts)
    prob /= prob.sum()

    def batch(idx: np.ndarray):
        i = torch.from_numpy(idx).to(dev)
        x = featurize(mz[i], it[i].float(), prec_t[i], adduct_t[i], mass_t[i])
        return x, unpack(fps[target_t[i]])

    model = FingerprintMLP(hidden=args.hidden).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = len(tr) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps_per_epoch)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    start, history, best = time.time(), [], -1.0
    for epoch in range(args.epochs):
        model.train()
        order = rng.choice(tr, size=steps_per_epoch * args.batch, replace=True, p=prob)
        total = 0.0
        for s in range(steps_per_epoch):
            x, y = batch(order[s * args.batch : (s + 1) * args.batch])
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                loss = F.binary_cross_entropy_with_logits(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
            if s % 500 == 0:
                log.info("epoch %d step %d/%d loss %.4f", epoch, s, steps_per_epoch, loss.item())
        model.eval()
        tani, vloss = [], []
        with torch.no_grad():
            for s in range(0, len(va), 8192):
                x, y = batch(va[s : s + 8192])
                logits = model(x).float()
                vloss.append(F.binary_cross_entropy_with_logits(logits, y).item())
                tani.append(soft_tanimoto(torch.sigmoid(logits), y).cpu())
        rec = {"epoch": epoch, "train_loss": total / steps_per_epoch, "val_loss": float(np.mean(vloss)),
               "val_tanimoto": float(torch.cat(tani).mean()), "minutes": round((time.time() - start) / 60, 1)}
        history.append(rec)
        log.info(json.dumps(rec))
        if rec["val_tanimoto"] > best:
            best = rec["val_tanimoto"]
            MODELS.mkdir(exist_ok=True)
            torch.save({"state": model.state_dict(), "hidden": args.hidden}, MODELS / f"{args.name}.pt")
        if (time.time() - start) / 3600 > args.max_hours:
            log.info("time budget reached")
            break
    (MODELS / f"{args.name}.json").write_text(json.dumps({"args": vars(args), "history": history}, indent=2))


if __name__ == "__main__":
    main()
