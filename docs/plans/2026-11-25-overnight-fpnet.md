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
| 03:19 | 4a. upload to global volume `casmi-data` (`/data/casmi/abo-train`, CPU pod `co97xxplk4s4dy` cpu3c $0.06/h, terminated) | 2.07 GB in 18 min (~1.9 MB/s over 4 rsync streams); SHA256 equal on the pod for pool_fp, spec_it, spec_mz, spec_meta | |
| 03:25 | 4b. benchmark, RTX 4090 secure $0.89/h (pod `f2oqn1exq40qhx`, EU-RO-1, 16 vCPU) | one process: 1,933 spec/s (their 5090 Laptop: ~900); VAL at 800 steps np 0.217, excl 0.334. Two processes on the card: 1,063 + 1,050 = 2,113 spec/s (+9%), GPU 100%, 22.5 of 24 GB. The run is GPU-bound, not CPU-bound as guessed from the per-item Python batching. | two pods, one seed each (~1.5 h, ~$1.4 each); one card with two runs would cost the same and take twice as long |
| 03:35 | 4c. training | seed 7 on `f2oqn1exq40qhx` (Ryzen 9 7950X host): 1,930 spec/s, GPU 85%. Second pod `7l3hi95ww315r1` (EPYC Rome host, 13 vCPU): 1,060 spec/s with the GPU at 5% and python at 100% of one core. The batch builder is single-threaded, so the run is GPU-bound only on a fast-CPU host; the 03:25 "GPU-bound" reading holds for that host only. | pod B terminated after ~7 min; seed 8 queued on pod A after seed 7 (sequential ~1.5 h each, cheaper than B at half speed) |
| 04:41 | 5a. FPNet candidate bits | all six splits written (holdout 5.0M structures in 35 min, sims 2.1-2.3M each ~14 min); empty rows 0.005-0.013% | |
| 04:55 | 4c. seed 7 done (40k steps, 1.4 h, ~1,970 spec/s) | EMA best at step 30k: VAL np 0.548, np-merged 0.608, excl 0.541 (their window MRR over the ±10 ppm pool). Plateau from ~26k; excl flat at 0.54 from 14k. Checkpoint chosen on np VAL; np molecules enter the ranker only as training rows, and the calibrated CV scores the holdout, which FPNet never saw, so the selection does not leak into the CV. sha256 checked after download. | seed 8 started on the same pod 04:55 |
| 06:20 | 5b. seed 7 through the pipeline (FPNet scores replace mfp; ranker bag with sim3 rows; fragments 0.6) | calibrated CV **0.343** vs 0.338 ref, paired CI [-0.000, +0.011]; plain mix 0.663 vs 0.656. FPNet sim scores need no fold-out model, as the sim structures are excluded from its training. | 2-seed bank next; then both models in one ranker |
| 06:23 | 4d. seed 8 done | EMA best at step 22k: VAL np 0.552, np-merged 0.595, excl 0.538 (same plateau as seed 7). sha256 checked. Pod `f2oqn1exq40qhx` deleted, list-pods empty; balance 13.08 -> 10.23 (**$2.85 tonight**). | |
| 07:02 | 5c. seeds 7+8 averaged (`fpnetabo2`) through the same pipeline | calibrated CV **0.344** vs 0.338, paired CI [+0.000, +0.012]; plain mix 0.664. Holdout S2 MRR 0.644 at gate 2.0. The second seed adds little (0.343 -> 0.344). | both models in one ranker next |
| 07:20 | 5d. **both models in one ranker** (`merge_cand_scores.py`: tani/emb from mfp, tani2/emb2 from fpnetabo2; training rows use the mfp fold-out model, holdout uses full mfp_e4, as in the ref) | calibrated CV **0.349** at fragment weight 0.6, CI vs ref [+0.006, +0.016]; vs FPNet alone [+0.001, +0.009]. Fragment-weight sweep (calibrated): ref 0.330 / 0.338 / 0.338 at 0 / 0.3 / 0.6, combo 0.345 / **0.352** / 0.349 (CI vs ref at 0.3: [+0.009, +0.019]). Holdout S2 MRR at gate 2.0: 0.650 (ref 0.626, FPNet alone 0.644). The ranker sees 34 features. | first clear gain since the sim rows; candidate for a probe (kernel needs FPNet bits for test candidates, ~30 min on 4 cores at the measured rate) |
| 07:55 | 4e. ablation λ=0 (no candidate cross-entropy, 40k steps, seed 7) | pod `88n3roebgwfzt8` landed on an EPYC 7352 host (slow single core), deleted after ~11 min; `ibe0112vspt6jl` (EPYC Genoa, 10 vCPU): 1,343 spec/s, GPU 20-99%, ~2.1 h | compare its VAL curve with seeds 7/8, then the same pipeline |
| 09:48 | 4f. λ=0 done | VAL at 40k: np 0.530, np-merged 0.592, nplib 0.746, syn 0.715, **excl 0.470** vs seed 7 / seed 8 at their best: np 0.548 / 0.552, excl 0.541 / 0.538, nplib 0.912 / 0.896. The seed spread is ~0.004; λ=0 loses 0.07 on excl and 0.17 on nplib. The candidate cross-entropy carries most of the ranking quality; bit BCE alone learns the bits more slowly and ranks worse. sha256 checked. Pod `ibe0112vspt6jl` deleted, list-pods empty; balance 8.04 (**$5.05 tonight**). | keep λ=1 |
| 10:19 | 5e. λ=0 model through the pipeline (`fpnetlam0`) | calibrated CV **0.329** vs 0.338 ref, CI [-0.015, -0.003]; λ=1 seed 7 gave 0.343. The VAL gap carries through the ranker. | |

## Reading and next steps

- FPNet retrained on our split (5,507 CV and simulation structures excluded by ik14c) is a better spectrum model
  than mfp_e4 on its own (calibrated CV 0.344 vs 0.338), and the two are complementary: one ranker with both
  models' scores reaches **0.352** (fragment weight 0.3), CI vs ref [+0.009, +0.019]. Seed averaging adds little.
- The candidate cross-entropy (λ=1) is essential: without it every validation set drops (excl -0.07).
- Caution from 2026-11-24: calibrated CV gains from ranker-side changes have transferred weakly (+0.008 CV gave
  +0.001 LB). A spectrum-model change is a different kind of gain, but only a probe can settle it.
- Probe recipe (not submitted): kernel computes FPNet bits for the test candidates (`casmi.abo.fingerprints`,
  ~30 min on 4 cores at the measured rate), FPNet logits for the test spectra (fpnet_abo_s7 + s8, 2 x 199 MB),
  merges them as tani2/emb2 next to mfp_e4, and uses a ranker bag trained on `mfpfo_fpnetabo2` frames with
  fragment weight 0.3. The training code, data and split exclusion are public or in this repo, which meets the
  reproducibility ruling.
- RunPod tonight: $5.05 of the $10 cap (4 RTX 4090 pods, 2 of them dropped within minutes for slow hosts, plus 1 CPU upload pod); no pods left.

## Probe preparation (2026-11-25, after Mehmet's go)

| Time | Step | Result |
|---|---|---|
| 11:56 | `casmi.abo.inference`: test spectra cleaned like the training cache (`clean_block`), molecule logits shared by CV scoring and the kernel | `read_spectra` equals the abo spec cache on 3,000 train rows (peaks, adduct, mode, CE); refactored CV scoring reproduces `cands_fpnetabo7_np_examples` exactly |
| 12:01 | deployment ranker bag `ranker_mfpabo2sim3_all_s0-4` (`train_ranker.py --model mfpfo_fpnetabo2 --analogs --extra-train sim k0-k2 --seeds 0-4`) | 34 features incl. tani2/emb2 |
| 12:18 | local kernel run on the np_examples S2 pseudo-competition | tani/emb/tani2/emb2 equal to the CV scores on all 893,281 rows; FPNet logits 73 s (GPU), FPNet bits 332 s locally. Kaggle estimate: bits ~105 min on 4 cores (mfp bits took 33 min for 1.94M rows, FPNet bits are ~3.2x slower; the overnight "~30 min" was wrong), total ~3 h |
| 12:25 | code dataset v-next: + fpnet_abo_s7/s8 (2 x 199 MB), fp_bits.npy, ranker_mfpabo2sim3_all_s0-4; all older files byte-identical | uploading |
| 12:56 | code dataset uploaded again with `-r zip` (the first version had no `src`); probe kernel v12 pushed (`CASMI_FPNET=fpnet_abo_s7.pt,fpnet_abo_s8.pt`, `ranker_mfpabo2sim3_all_s0-4`, frag w 0.3) | running |
| 14:43 | v12 submitted (ref 58884786) | **LB 0.354** vs 0.332 (v11): +0.022, more than the calibrated CV gain (+0.014). The spectrum-side gain transfers, unlike the earlier ranker-side ones. Merged to `main`, tag `sub/2026-11-25-fpnet` | |
