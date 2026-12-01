"""Train the dual-head spectrum model: fingerprint BCE + contrastive matching against isomers.

Same data rules as train_fpmodel.py: every structure of the np_examples / holdout_2000_s0
queries is removed from training AND from the decoy pool, and 2% of the remaining structures are
held out by key. Decoys for a spectrum are training structures within --decoy-ppm of its
structure's mass. Validation reports isomer retrieval: top-1 of the true structure against up to
--val-decoys same-mass structures, by embedding and by predicted-fingerprint Tanimoto. Each epoch
also runs the test-like validation of casmi.specval (answer MRR among the np_examples and holdout
PubChem candidates); --select spec (default) keeps the checkpoint with the best mean of those MRRs,
because isomer top-1 did not predict pipeline gains.

`--bank-decoys N` adds N same-formula PubChem negatives per spectrum from
data/interim/isomer_bank.npy (scripts/build_isomer_bank.py) to the training-structure decoys.
`--select wf` keeps the checkpoint with the best mean within-formula MRR (`<split>_wf` sets).

Writes models/<name>.pt (state, structure encoder, sizes) and models/<name>.json.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from train_fpmodel import load_rows, soft_tanimoto, unpack  # noqa: E402

from casmi.chem import neutral_mass  # noqa: E402
from casmi.contrastive import DualHeadMLP, StructureEncoder, info_nce, isomer_windows, sample_decoys  # noqa: E402
from casmi.data import INTERIM_DIR, PEAKS_INT, PEAKS_MZ, ROOT, STRUCTURE_MASS  # noqa: E402
from casmi.fpmodel import adduct_index, featurize  # noqa: E402
from casmi.peakformer import PeakTransformer  # noqa: E402
from casmi.specval import evaluate as spec_evaluate  # noqa: E402
from casmi.specval import load_candidate_set  # noqa: E402
from casmi.splits import KEY  # noqa: E402

log = logging.getLogger(__name__)
MODELS = ROOT / "models"
EVAL_CHUNK = 256


def decoy_pool(meta: pd.DataFrame, fp_row: pd.Series, train_keys: np.ndarray):
    """Fingerprint rows of training structures sorted by mass, and each row's position (-1 if absent)."""
    smiles_mass = pd.read_parquet(STRUCTURE_MASS).set_index("normalized_smiles")["mass"]
    key_mass = meta.drop_duplicates(KEY).set_index(KEY)["normalized_smiles"].map(smiles_mass)
    keys = pd.Index(np.unique(train_keys))
    m = key_mass.reindex(keys).to_numpy()
    rows = fp_row.reindex(keys).to_numpy()
    ok = np.isfinite(m) & np.isfinite(rows)
    order = np.argsort(m[ok], kind="stable")
    pool_rows, pool_mass = rows[ok][order].astype(np.int64), m[ok][order]
    pos = np.full(len(fp_row), -1, dtype=np.int64)
    pos[pool_rows] = np.arange(len(pool_rows))
    return pool_rows, pool_mass, pos


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="fpdual_v1")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=2048)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--decoys", type=int, default=32)
    p.add_argument("--decoy-ppm", type=float, default=10.0)
    p.add_argument("--temp", type=float, default=0.07)
    p.add_argument("--nce-weight", type=float, default=0.1)
    p.add_argument("--val-decoys", type=int, default=99)
    p.add_argument("--max-hours", type=float, default=2.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arch", choices=("mlp", "transformer"), default="mlp")
    p.add_argument("--d-model", type=int, default=256, help="transformer width")
    p.add_argument("--layers", type=int, default=4, help="transformer layers")
    p.add_argument("--heads", type=int, default=8, help="transformer heads")
    p.add_argument("--bank-decoys", type=int, default=0, help="same-formula PubChem negatives per spectrum")
    p.add_argument("--select", choices=("spec", "isomer", "wf"), default="spec",
                   help="checkpoint selection: test-like candidate MRR (casmi.specval) or isomer top-1")
    p.add_argument("--fp-kind", choices=("morgan", "mfp"), default="morgan",
                   help="structure fingerprint: 2048-bit Morgan or the casmi.multifp target (train_mfp.npy)")
    p.add_argument("--exclude-splits", nargs="*", default=[],
                   help="more split names (data/splits) whose structures are kept out of training")
    p.add_argument("--all-structures", action="store_true",
                   help="train on the CV split structures too (deployment refit; validation numbers are then in-sample)")
    p.add_argument("--save-every", action="store_true", help="also keep models/<name>_e<epoch>.pt for each epoch")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta, rows, fp_row = load_rows(tuple(args.exclude_splits), include_cv=args.all_structures)
    keys = meta[KEY].to_numpy()[rows]
    uniq = np.unique(keys)
    val_keys = set(rng.choice(uniq, size=len(uniq) // 50, replace=False))
    is_val = np.array([k in val_keys for k in keys])
    tr, va = rows[~is_val], rows[is_val]
    va = rng.choice(va, size=min(len(va), 30000), replace=False)
    pool_rows, pool_mass, pool_pos = decoy_pool(meta, fp_row, keys)  # train + val structures, no CV ones
    lo, hi = isomer_windows(pool_mass, args.decoy_ppm)
    log.info("train rows %d, val rows %d, decoy pool %d, median window %d", len(tr), len(va), len(pool_rows),
             int(np.median(hi - lo)))

    adduct = adduct_index(meta["adduct"].astype(str).to_numpy())
    prec = meta["precursor_mz"].to_numpy(np.float32)
    mass = np.array([neutral_mass(a, b) for a, b in zip(prec, meta["adduct"].astype(str))], dtype=np.float32)
    target = np.nan_to_num(fp_row.reindex(meta[KEY]).to_numpy(), nan=-1).astype(np.int64)
    mz = torch.from_numpy(np.load(PEAKS_MZ)).to(dev)
    it = torch.from_numpy(np.load(PEAKS_INT).astype(np.float16)).to(dev)
    prec_t, adduct_t, mass_t = (torch.from_numpy(a).to(dev) for a in (prec, adduct, mass))
    target_t = torch.from_numpy(target).to(dev)
    fps = torch.from_numpy(np.load(INTERIM_DIR / {"morgan": "train_fp.npy", "mfp": "train_mfp.npy"}[args.fp_kind])).to(dev)
    n_bits = fps.shape[1] * 8
    pool_rows_t, pool_pos_t = torch.from_numpy(pool_rows).to(dev), torch.from_numpy(pool_pos).to(dev)
    lo_t, hi_t = torch.from_numpy(lo).to(dev), torch.from_numpy(hi).to(dev)

    counts = pd.Series(keys[~is_val]).map(pd.Series(keys[~is_val]).value_counts()).to_numpy()
    prob = 1.0 / np.sqrt(counts)
    prob /= prob.sum()

    def inputs(idx: np.ndarray):
        i = torch.from_numpy(idx).to(dev)
        raw = (mz[i], it[i].float(), prec_t[i], adduct_t[i], mass_t[i])
        return (raw if args.arch == "transformer" else (featurize(*raw),)), target_t[i]

    def decoys(tgt: torch.Tensor, k: int):
        pos = pool_pos_t[tgt]
        has = pos >= 0
        pos_c = pos.clamp(min=0)
        idx, valid = sample_decoys(lo_t[pos_c], hi_t[pos_c], pos_c, k, gen)
        return pool_rows_t[idx], valid & has[:, None]

    arch_kwargs = (dict(d_model=args.d_model, layers=args.layers, heads=args.heads, dim=args.dim, n_bits=n_bits)
                   if args.arch == "transformer" else dict(hidden=args.hidden, dim=args.dim, n_bits=n_bits))
    spec_sets = [load_candidate_set(n, ROOT / "results", ROOT / "data" / "splits", within_formula=wf, fp_kind=args.fp_kind)
                 for wf in (False, True) for n in ("np_examples", "holdout_2000_s0")]
    if args.bank_decoys:
        stem = {"morgan": "isomer_bank", "mfp": "isomer_bank_mfp"}[args.fp_kind]  # scripts/build_isomer_bank.py --fp-kind
        bank = torch.from_numpy(np.load(INTERIM_DIR / f"{stem}.npy", mmap_mode="r")[:, :args.bank_decoys].copy())
        bank_valid = torch.from_numpy(np.load(INTERIM_DIR / f"{stem}_valid.npy")[:, :args.bank_decoys].copy())
        log.info("isomer bank %s, %.1f%% slots valid", tuple(bank.shape), 100 * bank_valid.float().mean().item())
    model = (PeakTransformer if args.arch == "transformer" else DualHeadMLP)(**arch_kwargs).to(dev)
    log.info("%s: %.1fM parameters", args.arch, sum(q.numel() for q in model.parameters()) / 1e6)
    senc = StructureEncoder(n_bits=n_bits, dim=args.dim).to(dev)
    params = list(model.parameters()) + list(senc.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    steps = len(tr) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    start, history, best = time.time(), [], -1.0
    for epoch in range(args.epochs):
        model.train()
        senc.train()
        order = rng.choice(tr, size=steps * args.batch, replace=True, p=prob)
        tot_bce = tot_nce = 0.0
        for s in range(steps):
            x, tgt = inputs(order[s * args.batch:(s + 1) * args.batch])
            dec_rows, valid = decoys(tgt, args.decoys)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                logits, z = model(*x)
                bce = F.binary_cross_entropy_with_logits(logits, unpack(fps[tgt]))
                z_pos = senc(unpack(fps[tgt]))
                dec_bits = unpack(fps[dec_rows.reshape(-1)]).reshape(len(tgt), args.decoys, -1)
                if args.bank_decoys:
                    t_cpu = tgt.cpu()
                    bank_bits = unpack(bank[t_cpu].to(dev).reshape(-1, bank.shape[2])).reshape(len(tgt), args.bank_decoys, -1)
                    dec_bits = torch.cat([dec_bits, bank_bits], dim=1)
                    valid = torch.cat([valid, bank_valid[t_cpu].to(dev)], dim=1)
                z_dec = senc(dec_bits.reshape(-1, dec_bits.shape[2])).reshape(len(tgt), dec_bits.shape[1], -1)
                nce = info_nce(z.float(), z_pos.float(), z_dec.float(), valid, args.temp,
                               same=tgt[:, None] == tgt[None, :])
                loss = bce + args.nce_weight * nce
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_bce += bce.item()
            tot_nce += nce.item()
            if s % 500 == 0:
                log.info("epoch %d step %d/%d bce %.4f nce %.3f", epoch, s, steps, bce.item(), nce.item())
        rec = {"epoch": epoch, "bce": tot_bce / steps, "nce": tot_nce / steps,
               **evaluate(model, senc, inputs, decoys, fps, va, args.val_decoys),
               **{k: v for cs in spec_sets for k, v in spec_evaluate(cs, model, senc, lambda r: inputs(r)[0], dev).items()},
               "minutes": round((time.time() - start) / 60, 1)}
        rec["spec_score"] = float(np.mean([rec[f"{cs.name}_{k}_mrr"] for cs in spec_sets[:2] for k in ("emb", "tani")]))
        rec["wf_score"] = float(np.mean([rec[f"{cs.name}_{k}_mrr"] for cs in spec_sets[2:] for k in ("emb", "tani")]))
        history.append(rec)
        log.info(json.dumps(rec))
        ckpt = {"state": model.state_dict(), "struct_state": senc.state_dict(), "hidden": args.hidden, "dim": args.dim,
                "arch": args.arch, "arch_kwargs": arch_kwargs,
                "n_bits": n_bits, "fp_kind": args.fp_kind}
        MODELS.mkdir(exist_ok=True)
        if args.save_every:
            torch.save(ckpt, MODELS / f"{args.name}_e{epoch}.pt")
        key = {"spec": rec["spec_score"], "wf": rec["wf_score"], "isomer": rec["val_top1_emb"]}[args.select]
        if key > best:
            best = key
            torch.save(ckpt, MODELS / f"{args.name}.pt")
        if (time.time() - start) / 3600 > args.max_hours:
            log.info("time budget reached")
            break
    (MODELS / f"{args.name}.json").write_text(json.dumps({"args": vars(args), "history": history}, indent=2))


@torch.no_grad()
def evaluate(model, senc, inputs, decoys, fps, va: np.ndarray, k: int) -> dict:
    """Isomer retrieval on held-out structures: rank of the truth among same-mass decoys."""
    model.eval()
    senc.eval()
    gen_state = torch.random.get_rng_state()
    top_emb, top_tani, tani_all, n_dec = [], [], [], []
    for s in range(0, len(va), EVAL_CHUNK):  # (chunk, k+1, 2048) float bits must fit a 4 GB GPU
        x, tgt = inputs(va[s:s + EVAL_CHUNK])
        logits, z = model(*x)
        dec_rows, valid = decoys(tgt, k)
        cand = torch.cat([tgt[:, None], dec_rows], 1)
        bits = unpack(fps[cand.reshape(-1)]).reshape(len(tgt), k + 1, -1)
        score_emb = torch.einsum("bd,bkd->bk", z, senc(bits.reshape(-1, bits.shape[-1])).reshape(len(tgt), k + 1, -1))
        prob = torch.sigmoid(logits.float())
        inter = torch.einsum("bn,bkn->bk", prob, bits)
        score_t = inter / (prob.sum(1, keepdim=True) + bits.sum(2) - inter).clamp(min=1e-6)
        mask = torch.cat([torch.ones_like(valid[:, :1]), valid], 1)
        for score, out in ((score_emb, top_emb), (score_t, top_tani)):
            sc = score.masked_fill(~mask, -1e9)
            out.append((sc[:, 1:] < sc[:, :1]).all(1).float().cpu())
        tani_all.append(soft_tanimoto(prob, bits[:, 0]).cpu())
        n_dec.append(valid.sum(1).float().cpu())
    torch.random.set_rng_state(gen_state)
    return {"val_top1_emb": float(torch.cat(top_emb).mean()), "val_top1_tani": float(torch.cat(top_tani).mean()),
            "val_tanimoto": float(torch.cat(tani_all).mean()), "val_mean_decoys": float(torch.cat(n_dec).mean())}


if __name__ == "__main__":
    main()
