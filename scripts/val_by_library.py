"""Isomer top-1 on the train_contrastive validation rows, split by library, for the checkpoints given
on the command line (default: fpdual_v1 peakformer_smoke)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, pandas as pd, torch
from train_fpmodel import load_rows, unpack
from train_contrastive import decoy_pool
from casmi.chem import neutral_mass
from casmi.contrastive import isomer_windows, sample_decoys, load_dual
from casmi.data import INTERIM_DIR, PEAKS_INT, PEAKS_MZ
from casmi.fpmodel import adduct_index, featurize
from casmi.peakformer import PeakTransformer
from casmi.splits import KEY

dev = torch.device("cuda")
rng = np.random.default_rng(0)
meta, rows, fp_row = load_rows()
keys = meta[KEY].to_numpy()[rows]
uniq = np.unique(keys)
val_keys = set(rng.choice(uniq, size=len(uniq) // 50, replace=False))
is_val = np.array([k in val_keys for k in keys])
va = rng.choice(rows[is_val], size=min(is_val.sum(), 30000), replace=False)
pool_rows, pool_mass, pool_pos = decoy_pool(meta, fp_row, keys)
lo, hi = isomer_windows(pool_mass, 10.0)
add = meta["adduct"].astype(str).to_numpy()
prec = meta["precursor_mz"].to_numpy(np.float32)
mass = np.array([neutral_mass(a, b) for a, b in zip(prec, add)], dtype=np.float32)
target = np.nan_to_num(fp_row.reindex(meta[KEY]).to_numpy(), nan=-1).astype(np.int64)
mz = np.load(PEAKS_MZ, mmap_mode="r"); it = np.load(PEAKS_INT, mmap_mode="r")
fps = torch.from_numpy(np.load(INTERIM_DIR / "train_fp.npy")).to(dev)
k = 99
gen = torch.Generator().manual_seed(123)
va = np.sort(va)
tgt_all = torch.from_numpy(target[va]).to(dev)
pos = torch.from_numpy(pool_pos).to(dev)[tgt_all]
has = pos >= 0
pc = pos.clamp(min=0)
idx, valid = sample_decoys(torch.from_numpy(lo).to(dev)[pc], torch.from_numpy(hi).to(dev)[pc], pc, k, gen)
dec_all = torch.from_numpy(pool_rows).to(dev)[idx]
valid = valid & has[:, None]
lib = meta["ingest_lib"].astype(str).to_numpy()[va]
res = {}
for name in sys.argv[1:] or ("fpdual_v1", "peakformer_smoke"):
    model, senc = load_dual(ROOT / "models" / f"{name}.pt", dev)
    raw = isinstance(model, PeakTransformer)
    hits_e, hits_t = [], []
    with torch.no_grad():
        for s in range(0, len(va), 256):
            r = va[s:s + 256]
            t = tuple(torch.from_numpy(np.ascontiguousarray(a)).to(dev) for a in
                      (mz[r], it[r].astype(np.float32), prec[r], adduct_index(add[r]), mass[r]))
            logits, z = model(*(t if raw else (featurize(*t),)))
            tg = tgt_all[s:s + 256]; dr = dec_all[s:s + 256]; vd = valid[s:s + 256]
            cand = torch.cat([tg[:, None], dr], 1)
            bits = unpack(fps[cand.reshape(-1)]).reshape(len(tg), k + 1, -1)
            se = torch.einsum("bd,bkd->bk", z, senc(bits.reshape(-1, bits.shape[-1])).reshape(len(tg), k + 1, -1))
            p = torch.sigmoid(logits.float()); inter = torch.einsum("bn,bkn->bk", p, bits)
            st = inter / (p.sum(1, keepdim=True) + bits.sum(2) - inter).clamp(min=1e-6)
            mask = torch.cat([torch.ones_like(vd[:, :1]), vd], 1)
            for sc, out in ((se, hits_e), (st, hits_t)):
                sc = sc.masked_fill(~mask, -1e9)
                out.append((sc[:, 1:] < sc[:, :1]).all(1).cpu().numpy())
    res[(name, "emb")] = np.concatenate(hits_e); res[(name, "tani")] = np.concatenate(hits_t)
df = pd.DataFrame({f"{a}_{b}": v for (a, b), v in res.items()}); df["lib"] = lib
out = df.groupby("lib").mean().assign(n=df.groupby("lib").size())
out.loc["ALL"] = list(df.drop(columns="lib").mean()) + [len(df)]
print(out.round(3).to_string())
