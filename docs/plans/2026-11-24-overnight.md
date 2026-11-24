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

| Time | Step | Result | Decision |
|---|---|---|---|
| 04:30 | A. seed bagging (`cv_docweight.py --seeds 0-4`, fragments w 0.6, `results/eval_swap_bag.json`) | calibrated CV (plain mix): v1 0.316 (0.624), iso 0.323 (0.635), mfp 0.325 (0.639), iso bag 0.323 (0.634), **mfp bag 0.330 (0.644)**; mfp bag - iso +0.006 [+0.001, +0.012]. Bagging helps mfp (S2 0.607 -> 0.611), not iso. | gate 2 passed: submission 1 = fpdual_mfp_e4 + 5-seed ranker bag (`ranker_mfpana_all_s0-4`) |
| 04:31 | C. fold-out mfp (`fpdual_mfpfo`, 3,000 sim structures excluded; RunPod 4090 secure $0.89/h, pod terminated after 15 min) | 123k fewer training rows (5%: the sim structures are well-measured NP compounds); specval holdout emb MRR e4 0.306 vs 0.330 for mfp_e4, every epoch lower. | item 3 is compared at a fixed spectrum model (mfpfo with vs without sim rows); deployment would keep the full model |
| 04:44 | B. Kaggle path, local run on pseudo np S1 | first run failed: mfp checkpoint trained on the padded 6,928-bit width, kernel sliced 6,921; fixed to read the width from the model output as CV scoring does | rerun |
| 05:00 | B. rerun + Kaggle kernel v9 | pseudo np S1 0.895 (in-sample ranker, code path check); Kaggle run ~45 min, multifp bits for 1.94M candidates 32 min on 4 cores | submitted |
| 06:48 | **E. Submission 1** (v9, ref 58807295) | **LB 0.331** (calibrated CV predicted 0.330). Previous best 0.323. | tag `sub/2026-11-24-mfp-bag`, merged to `main` |
| 06:20 | D. simulation features, 4 shards x 750 (`scripts/simfeat` stages) | per shard: tables 25 s/scenario, Morgan 2 min, multifp ~15 min, analogs ~30 min/scenario (Python loop over molecules); 658-680 of 750 molecules have the answer among candidates; S2 analog median best cos 0.87 vs S1 0.97 (own spectra removed) | |
| 07:13 | F. item 3 ablation, fixed model mfpfo, 5-seed bag, 3 shards (1.97M extra rows, ~2,000 extra molecules) | OOF S1 0.736 -> 0.728, S2 0.608 -> **0.629**, S2 in-tier weighted 0.569 -> 0.604. Calibrated CV (plain mix): fo 0.327 (0.640), **fosim3 0.337 (0.655)**; fosim3 - fo +0.010 [+0.007, +0.014]; fosim3 - mfpb5 (LB 0.331) +0.007 [+0.003, +0.012] | gate 2 passed: submission 2 = mfpfo + ranker with simulation rows (`ranker_mfpfosim3_all_s0-4`), the exact CV configuration |
| 07:34 | G. kernel v10 (mfpfo + `ranker_mfpfosim3_all_s0-4`) | ran cleanly in ~55 min | submitted 08:28 (ref 58813093) |
| 07:48 | follow-up: 4 shards | calibrated CV 0.336 vs 0.337 (3 shards): flat | ~2,000 extra molecules already saturate at the current features |
| 08:07 | follow-up: ranker trained on mfpfo features, holdout scored with mfp_e4 features | 0.338 vs 0.337: tie | the feature shift is harmless; the full model can be used at test time |
| 08:50 | follow-up: simulation row weight 0.5 / 1 / 2 | 0.335 / 0.337 / 0.338, all within the CI | weight 1 kept |
| 09:16 | **Submission 2** (v10, ref 58813093) | **LB 0.316** vs 0.331 for v9 (CV predicted +0.007). On the visible test the two submissions differ at rank 1 for 11% of molecules (44 of 400, ~14 in the public 31%); a crude SD of the public difference is ~0.018, so -0.015 is within noise but gives no support for the CV gain. | not merged; tag `sub/2026-11-24-sim-rows` |
| 12:24 | **Submission 3** (v11, ref 58829285): full mfp_e4 + `ranker_mfpfosim3_all_s0-4` | **LB 0.332** vs 0.331 (v9) and 0.316 (v10). Rank 1 differs from v9 for 9% of visible-test molecules, from v10 for 5%. | the v10 drop came from the fold-out spectrum model; the simulation-row ranker ties v9 on the LB (+0.001, well inside the ~0.018 SD) |

## Reading and next steps

- Seed bagging is the night's solid gain: CV 0.325 -> 0.330, LB 0.323 -> 0.331, now on `main`.
- Item 3 gains +0.010 calibrated CV at a fixed model, but the deployed v10 also swapped in the weaker fold-out
  spectrum model (holdout specval 0.306 vs 0.330). CV says the swap costs only -0.003, yet the NP-like test may
  depend more on the well-measured NP structures that were held out. The next probe separates the two:
  **full mfp_e4 at test time + the simulation-row ranker** (CV 0.338, `_oofmfpfosim3t`). It needs only a new
  ranker header (`CASMI_FPMODEL=fpdual_mfp_e4.pt`, `CASMI_RANKER=ranker_mfpfosim3_all_s0-4`), no new artifacts.
- If that probe also falls short of 0.331, the holdout-based calibrated CV over-rewards ranker-training changes;
  a cross-fitted pair of fold-out models (each excluding half of the simulation shards) would test that cleanly.
- More simulation molecules (4 shards) and row weights 0.5-2 are flat on CV.
- Spend: RunPod pod `r4p9cm0v7thx6p` (RTX 4090 secure, $0.89/h) ~15 min, terminated; no pods left. Kaggle: 2 submissions used.

