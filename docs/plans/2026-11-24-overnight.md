# Overnight plan, 2026-11-24 04:15 → 10:30

Budget: RunPod pods ≤ $1/h; 1 Kaggle submission, a second only if item 3 passes gate 2.
Decisions use the calibrated CV (`eval_spectrum_swap.py`) with paired CIs.

| Time | Step | Resource | Gate / output |
|---|---|---|---|
| 04:15-05:00 | A. Ranker seed bagging: `cv_docweight.py --seeds 0 1 2 3 4` for mfp and iso, fragments w 0.6, calibrated CV | local CPU | bagged vs single-seed CI; picks the system for submission 1 |
| 04:20-05:00 | B. Kaggle path for mfp (1.10): multifp candidate bits in `predict_v2.py`, `mfp_bits.npy` in the code dataset, comma-separated ranker list for bagging | local | local dry run on the pseudo competition: parity and runtime |
| 05:00-06:00 | C. Simulation split (3.1): 3,000 structures outside the CV splits in 4 shards (`make_sim_split.py`); fold-out mfp model trained without them (`--exclude-splits`) | local CPU, RunPod 4090 (~$0.6/h, ~20 min) | specval of the fold-out model ≈ mfp_e4 |
| 05:30-08:30 | D. Simulation features: candidate tables, candidate fps (Morgan + multifp), analog features per shard; score with the fold-out model; re-score np + holdout with it | local CPU (shards in parallel), RunPod CPU if too slow | leakage check: no own spectrum in S2 references |
| ~07:30 | E. Submission 1: best of A (bagged mfp if it beats iso) | Kaggle | LB |
| 08:30-09:30 | F. Item 3 ablation: fold-out model, ranker with vs without the simulation rows (same features) | local CPU | calibrated CV CI > 0 |
| ~09:45 | G. Submission 2, only if F passes | Kaggle | LB |
| 10:30 | Report in the results log, pods terminated, vault `/tldr` | | |

## Results

(filled in during the night)
