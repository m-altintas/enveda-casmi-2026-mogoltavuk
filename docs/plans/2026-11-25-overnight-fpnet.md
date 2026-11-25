# Overnight plan 2026-11-25: FPNet retrained on our split

Branch `exp/fpnet-transformer`. Basis: `docs/research/2026-11-25-host-rulings.md` (reproducibility rule; retraining
with `ahmedberatozer/casmi26-training-code` is permitted) and the gap analysis (`2026-11-22-frozen-core-gap.md`).
Budget: RunPod ≤ $10 in total (balance $13.08 at start); no Kaggle submission tonight.

## Steps

| # | Step | Resource | Check |
|---|---|---|---|
| 1 | Port `fpnet.py`, `traindata.py`, `06_train_fpnet.py` into `casmi.abo` / `scripts/train_fpnet_abo.py`; exclude our CV and simulation structures by ik14c | local | no excluded structure among training spectra |
| 2 | Inputs: public `casmi26-spec-cache` and `casmi26-v2-pool` | local | SHA256 of the spec cache matches its README; pool fingerprints reproduce bit for bit from SMILES |
| 3 | Smoke test, 400 steps | GTX 1650 Ti | loss falls, checkpoint loads |
| 4 | Throughput benchmark on one RTX 4090 (one process, then two), then the default recipe (40k steps, batch 256) for seeds 7 and 8 | RunPod 4090 secure | GPU utilisation decides one or two runs per card |
| 5 | Candidate scores (`emb` = f·z of the averaged single/merged logits, `tani` = Tanimoto to the predicted bits) for np, holdout and the four simulation shards; ranker retrained; calibrated CV against mfp_e4 + sim3 bag (0.338) | local CPU | paired bootstrap CI |

## Results

| Time | Step | Result | Decision |
|---|---|---|---|
| 02:45 | 1. port (`casmi.abo`, `scripts/train_fpnet_abo.py`) | their `train_structs.key` equals our ik14c for every split structure (np 250/250, holdout 2000/2000, sim 2,999/3,000). Exclusion by key also removes key twins: 5,507 structures (np keeps its own fold label for validation); 2,267,869 training spectra of 2,539,608 (their default holdout: 2,409,534). | |
| 02:50 | 2. inputs | spec-cache SHA256 equal to its README for all 5 files. Pool fingerprints recomputed from SMILES with our RDKit equal `pool_fp.npy` bit for bit on 500 random rows (`tests/test_abo_fingerprints.py`). Spec cache rows are aligned with train.parquet (precursor, adduct, peak count equal on every row; key 99.99%). | |
| 03:00 | 3. smoke test (GTX 1650 Ti, batch 32, fp32, 400 steps) | bce 0.70 -> 0.48; VAL np 0.119, excl 0.230; checkpoint loads and gives finite logits. 53 spec/s. | |
| 03:07 | 5a. FPNet candidate bits (`build_candidate_fps.py --abo`) | np_examples 859,167 structures in 7.2 min (~2,000/s on 10 workers), 44 empty | rest running (~2 h) |
