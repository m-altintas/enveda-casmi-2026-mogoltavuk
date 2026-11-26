# Plan: port Engine 2 (documentation-free second engine) and fuse it by RRF

Date: 2026-11-25. Gap-closing plan item 4, re-scoped from "assemble from validated parts" to "port the
engine whole". Branch: `exp/engine2` (from `exp/fpnet-transformer-entropy`, which it reuses).

## Why whole, not piecewise

The public core's fusion gain (+0.015 FS 21, +0.018 FS 43 with ICE fallback) comes from two engines making
different errors, not from any one feature. Moving Engine 2's features into our ranker gives one stronger
ranker but no second, decorrelated opinion; our earlier RRF was neutral for exactly that reason (both
rankers shared their features). The gate therefore applies to the engine as a unit (standalone CV, error
correlation, fusion CV); its internals are ablated after the gain is shown.

## What Engine 2 is (read from the frozen payload, FCELL 32; sources in `<scratchpad>/frozen/eng/`)

| Part | Detail |
|---|---|
| Candidates | Pool only: train ∪ COCONUT (710,701, already in `data/external/abo-v2-pool`) ∪ ChEBI/LIPID MAPS ∪ PubChemLite. ±10 ppm of the median neutral mass, 30 ppm fallback. No PubChem window, no documentation. |
| Library channel | Entropy similarity (own numba kernel: intensity floor 0.002, ≤256 peaks, entropy weighting when S < 3, 0.01 Da) against every library row in the window, plus a precursor-shifted variant; per structure max, mean, shifted max, spectrum count. Library mass from the molecular formula where available. |
| Analog channel | One representative spectrum per pool structure (timsTOF first, then most peaks), shifted entropy search within ±200 Da, top 200 analog structures; also per polarity. |
| Spectrum model | FPNet logits, mean of per-spectrum and merged-spectrum; candidate score f·z = fingerprint · logits, with z-score, rank, norm, argmax flag. |
| Fragments | MetFrag-lite (1-2 bond breaks, ±2 H), adduct-specific charge carriers. |
| Rankers | (a) "pv": 31 features (`pv.rank_features`), HGB bag, priors 0.30/0.60 × 4 seeds; (b) "ours": blocks base (no FP) + mass + libx + anapol + fragx, HGB bag, priors 0.35/0.55 × 2 seeds. Within-molecule rank blend 0.88 a + 0.12 b. Top 40 by metric identity. |
| Training rows | Shipped `rank_train.npz` (X, Y, M: class-1 / class-2 simulation) and `sim_rank_rows_nofp.npz` ("7 query sets"). **The generator is not public**; we build these rows with our split machinery. |
| Fusion into the core | Weighted RRF on metric identity, `1/(3 + r1) + 0.6/(3 + r2)`. |

## Steps

| # | Step | Verification |
|---|---|---|
| E0 | Provenance and licence of `pv.py` / `casmi_engine.py` (prvsiyan public notebook, Gluzdov's additions); port verbatim into `src/casmi/engine2/` (kernels, channels, features), keeping the `# ADDED` markers | unit tests: `entropy_sim` vs `ms_entropy` on random pairs; `neutral_mass` vs `casmi.chem`; `rank_features` gives 31 columns; `fragment_masses` on known molecules |
| E1 | Pool: abo-v2-pool fingerprints in our FPNet bit space; ChEBI/LMSD and PubChemLite deferred (+0.001-0.004) | recall of holdout and sim answers in the pool, by source (COCONUT / train only) |
| E2 | **Realism of class-2 simulation:** under S2, a withheld structure stays in the pool only if an external catalogue (COCONUT etc.) has it, not because it is a train structure; otherwise the S2 answer is always present, unlike the test | answer-in-pool rate under S2 vs the test estimate; ablation with and without the rule |
| E3 | Channels per split and scenario on full raw peaks (not our 64-peak cache), library and representatives built from `Split.reference_rows` | leakage tests (no withheld row in library or analog lists; query rows never searched); parity with the original code on a few molecules where nothing is withheld |
| E4 | FPNet logits for every query molecule from `fpnet_abo_s7` + `s8` (trained without CV and sim structures) | logits equal to the probe kernel's on np_examples |
| E5 | Fragments: `pool_frag_mass` for the pool, computed for train-only structures | coverage; spot checks against `fragment_masses` |
| E6 | Training rows: S1-sim and S2-sim from sim3000 k0-k3 and np_examples; holdout split into the two CV folds as in `cv_docweight.py` | row counts, answer-present rate per scenario, label sanity |
| E7 | Rankers (a) and (b), blend 0.88; out-of-fold scores on holdout | **gate A:** standalone plain and calibrated CV (reference: our doc-free ranker, calibrated 0.288) |
| E8 | Error correlation with Engine 1 OOF (molecules with the answer in one engine's top k but not the other's) | diagnostic; low disagreement → stop before fusion |
| E9 | RRF on metric identity, weight sweep (0.3-1.0); rank-2 insert variant separately | **gate B:** calibrated CV, paired CI vs 0.352 above zero |
| E10 | Kaggle: Engine 2 in a subprocess of the probe kernel (as the core does), reusing the kernel's FPNet logits; time and RAM budget | pseudo-competition parity; total runtime within 9 h |
| E11 | Probe; then internal ablations (no analogs, no shifted library, no fragments, ranker a or b alone) | gate 3; ablation table |

## Resources and time

Local CPU (12 cores, 15 GB). The raw-peak library is about 3.5 GB in RAM (the core's own figure). Channel
computation is numba-parallel over mass windows; estimate before the full run on one sim shard.
About 2-3 days to gate B. No RunPod needed unless E3 is RAM-bound.

## Risks

- **Training-row generator unknown:** our rows will differ from the shipped ones; this is the price of
  reproducibility and is measured, not assumed, by gate A.
- **S2 realism (E2):** without the pool rule, class-2 simulation is easier than the test and the rankers
  learn to over-trust pool membership.
- **Correlated errors:** Engine 2 shares FPNet with Engine 1 (tani2/emb2), so decorrelation may be
  smaller than in the core; E8 decides before any fusion work.
- **Kaggle runtime:** the core allowed the engine 4 h; our kernel already uses ~3 h.

## Results log

| Date | Step | Result | Next |
|---|---|---|---|
| 2026-11-25 | E3 channels, np / holdout / sim k0-k2, both scenarios | 0.25-0.27 s per spectrum (numba, 12 cores), peak RSS ~7.4 GB; leakage asserts pass; the S2 rule removes 164-468 pool structures per split | E5-E6 |
| 2026-11-25 | E5-E6 rows | holdout 301,357 rows (31 + 54 features); answer in the candidate list S1 1,825 / S2 1,398 of 2,000 molecules (91% / 70%) | E7 |
| 2026-11-25 | E7 rankers, holdout two-fold (~4 min a fold) | plain S1 0.790, S2 0.493; **calibrated 0.354** (pv bag alone 0.354, ours alone 0.332). **Gate A passed** (doc-free reference 0.288; Engine 1 v13 0.363) | E8-E9 |
| 2026-11-25 | E8 error overlap vs Engine 1 (`_oofentbag`, frag w 0.3) | per-molecule RR correlation S1 0.76, S2 0.41; top-1 only in E1 / only in E2: S1 130 / 156, S2 551 / 135; oracle max S1 0.835, S2 0.744 | E9 |
| 2026-11-25 | E9 RRF `1/(k+r1) + w/(k+r2)` on the key, (w, k) picked on one fold and scored on the other (`scripts/fuse_engines.py`) | E1 alone 0.363, **fused 0.401, paired CI [+0.029, +0.048]**; S1 0.791, S2 0.684. Flat for k <= 1 and w 0.5-0.75 (0.400-0.404); deployed w 0.5, k 0.5. **Gate B passed** | E10 |
| 2026-11-26 | E10 Kaggle stage (`casmi.engine2.runtime`, `engine2_fused` in `kaggle/predict_v2.py` after the fragment stage; HGBs fitted in the kernel on `e2train.npz` = 689,972 rows of np + holdout + sims; pool files in the code dataset) | parity on the np_examples S1 full pseudo-comp: all 250 channel records and all 21,940 Xpv/Xours rows identical to CV. Local whole run 35 min, peak RSS 10.4 GB (channels 7 min, fits 3 min, scoring 1 min). Fused 0.883 vs Engine 1 0.856 on that pseudo-comp (key match; official metric 0.910) | probe v14 pushed 01:25 |
| 2026-11-26 | v14 on Kaggle: kernel run ~2.8 h (Engine 2 stage 59 min: channels 31, fits 10, scoring 18), no fallback | **LB 0.376** vs v13 0.373 (+0.003, CV gain was +0.038). Merged to `main`, tag `sub/2026-11-26-engine2` | E11 ablations; check why the LB gain is so much smaller than CV |
