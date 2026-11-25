# Plan: closing the gap to the public core (0.323 → 0.465 / 0.498)

Date: 2026-11-23. Branch for item 1: `exp/fpnet-multibit`. Basis: `docs/research/2026-11-22-frozen-core-gap.md`
(gap analysis), `docs/research/2026-11-22-new-public-notebooks.md` (overlays), and the tests run since
(`docs/reports/2026-11-22-cheap-gap-tests.md`, `2026-11-23-glacier-formula-reorder.md`, fpdual_iso in
`results/leaderboard.md`).

## Starting point

- Best public LB 0.323 (fragment weight 0.6; fpdual_iso ties it and is better on calibrated CV, 0.316 → 0.323).
- Without documentation features our pipeline scores 0.295; the public core's documentation-free
  Engine 2 alone scores 0.341, and the core without its documentation terms is estimated at 0.43-0.44.
  The gap is therefore mainly spectral and structural evidence, not documentation.
- Already tested without gain: logit-sum scoring for our models, pool-first layout (LB 0.284), RRF with
  the doc-free ranker (neutral), peak transformer (±0). GLACIER within formula: about +0.004.

## Working principle: three gates per component

To keep every component interpretable, nothing is built as an opaque bundle.

1. **Standalone measurement** with the component's own metric (`casmi.specval` for spectrum models;
   single-feature S1/S2 MRR for library and analog evidence).
2. **Feature in the existing ranker**, one factor at a time, with an ablation table (old / new / both) on
   the calibrated CV (`calibrate_cv.py`, `eval_spectrum_swap.py`) and paired bootstrap CIs.
3. **Leaderboard probe** only when gate 2 shows a CI above zero.

The documentation-free second engine (item 4) is assembled only from components that have passed
gates 1 and 2 individually.

## Priority order

| Order | Item | Resource | Estimate |
|---|---|---|---|
| 1 | Item 1 gates (1.1-1.3, 1.10 dry run) + item 3.0 audit | local CPU, Kaggle (no submit), RunPod | 2-3 days |
| 2 | Item 1 full (1.4-1.11) | RunPod (≤ $1/h pods) | 3-4 days |
| 3 | Item 2 | local CPU | 2-3 days |
| 4 | Item 3 (3.1-3.4) | local CPU, RunPod CPU if RAM-bound | 2-3 days |
| 5 | Item 4: second engine + RRF | local CPU | 1-2 days |
| fill | Items 5 and 7 (cheap parts) while GPU jobs run | local CPU | hours each |
| last | Item 6, rest of item 7 | — | only if time remains |

Final submission deadline 2026-12-14; each item closes with its own probe, so partial completion still
leaves measured gains on `main`.

## Item 1: FPNet-class spectrum model (prioritised)

Goal: a stronger spectrum-to-structure model. Earlier attempts (fpdual_v2_e4, peak transformer) did not
reach the LB; the differences to FPNet are therefore added and measured one at a time.

| # | Step | Verification |
|---|---|---|
| 1.1 | Target fingerprint: Morgan r2 4096 + Morgan r3 4096 + RDKit path-6 2048 + MACCS; keep ~7k bits by frequency over train structures | bit frequency and collision statistics; time to compute for 1.9M candidates |
| 1.2 | Regenerate CV candidate fingerprints (`candfp_*`, currently 2048-bit Morgan) for the new target | sizes, runtime, spot checks against RDKit |
| 1.3 | **Ablation A, target only:** current MLP input, new multi-fingerprint target, BCE | `specval` (Tanimoto and f·z) vs fpdual_v1 and fpdual_iso_e4 |
| 1.4 | Input representation: exact m/z and neutral-loss tokens, √intensity, ≤ 8 peaks per 50 Da and ≤ 128 total, global token (precursor, CE, adduct, instrument, polarity) | featurizer unit tests (neutral loss, adduct indices, peak filtering) |
| 1.5 | **Ablation B, architecture:** 6-layer transformer, same target as A | `specval` vs A: separates target and architecture effects |
| 1.6 | Molecule aggregation: mean of per-spectrum logits and of per-polarity merged-spectrum logits | molecule-level `specval` vs plain mean |
| 1.7 | Same-formula negative head (fpdual_iso recipe) as a separate on/off ablation | within-formula `specval` |
| 1.8 | RunPod training: data once on a global volume, checkpoint per epoch, selection by `specval`, CV structures and the item 3.1 simulation fold excluded | loss curves, per-epoch `specval`; cost estimate $3-8 |
| 1.9 | Ranker features: f·z, its z-score, rank, gap to best | calibrated CV ablation: fpdual_iso / new model / both |
| 1.10 | Kaggle path: candidate fingerprints for 1.9M rows and transformer inference on CPU | parity on a pseudo competition; runtime within 9 h |
| 1.11 | Probe; then seed ensemble | gate 3 |

Gates before the large training run:
- **Runtime dry run (1.10 first):** random-weight transformer and 7k-bit candidate fingerprints in a
  Kaggle CPU kernel, no submission. If over budget, redesign (fewer bits, smaller model, GPU notebook).
- **Target ablation (1.3):** continue to the transformer if holdout `specval` improves clearly over
  fpdual_iso (≈ +0.02); otherwise review before spending GPU time.

Risks: spectral gains that the ranker does not use (fpdual_v2_e4: +0.06 spectral, −0.012 LB); the public
FPNet panel score (0.512) is partly in-sample; CPU inference time on Kaggle.

## Item 2: library and analog similarity

Goal: replace the 1 Da binned cosine with 0.01 Da entropy similarity, a precursor-shifted variant and
richer analog features (the main source of Engine 2's documentation-free 0.341).

| # | Step | Verification |
|---|---|---|
| 2.1 | Survey existing implementations (e.g. `ms_entropy` / Flash Entropy): licence, offline install, speed | index and search time over 2.5M spectra on Kaggle CPU |
| 2.2 | Entropy similarity with low-entropy weighting, precursor-shift (hybrid) variant | unit tests: self = 1, shifted copy high only for the shifted variant, agreement with the package |
| 2.3 | Library features: max, mean and shifted max per candidate; reference mass from the formula | standalone S1 MRR, library score only, vs binned cosine |
| 2.4 | Analog features: one representative per structure within ±200 Da (timsTOF first, then most peaks), top 200 analogs, Tanimoto·sim³ and ·sim⁶, per-polarity lists | standalone S2 MRR, analog score only, vs current `ana_*` |
| 2.5 | Ranker retrain | calibrated CV ablation: old / new library / new library + analog / all |
| 2.6 | Kaggle predictor | pseudo-competition parity, runtime and RAM |
| 2.7 | Probe | gate 3 |

Risks: entropy search time on Kaggle (fallback: restrict to mass windows); library gains help class 1
(~17-21% of the test), analog gains class 2.

## Item 3: ranker trained on simulated novelty

Goal: teach the ranker what to trust with and without a library match, on a class mix like the test's.

| # | Step | Verification |
|---|---|---|
| 3.0 | Audit: which rows, S1/S2 shares, splits and weights the current ranker is trained on | short written report (reading and measuring, no code) |
| 3.1 | Simulation set: N train molecules outside the CV holdout (5-10k, NP-weighted, timsTOF where possible), each with a class-1-sim table (reference kept) and a class-2-sim table (reference removed), built with the existing feature code | leakage test (a molecule's own spectra never enter its library or analog features); same code path as S1/S2 |
| 3.2 | Prior weights for class-1-sim vs class-2-sim rows (e.g. 0.3/0.7), a few values consistent with the calibrated class mix | calibrated CV on the holdout (disjoint from the simulation set), paired CI vs the current ranker |
| 3.3 | Model type: LambdaRank vs binary classifier (the core uses HistGradientBoosting classifiers), single difference | same table, same measurement |
| 3.4 | Probe | gate 3 |

Item 3 is first run with today's features, so the effect of training data is measured separately from
the feature effects of items 1 and 2.

**Audit result (3.0, 2026-11-23).** The ranker already trains on simulated novelty: each molecule enters
twice, as S1 (library spectra withheld, class-1-sim) and S2 (all spectra withheld, class-2-sim), weighted
0.2 / 0.8 (`train_ranker.py`, `MIX_S1`). Rows per molecule: the answer, library candidates, top 200 by
documentation, top 200 by Tanimoto and 200 random others (`casmi.ranker.subsample`). Molecules whose
answer is not among the candidates are dropped. The training set is small: about 2,000 molecules
(np_examples 245 + holdout ~1,800 with the answer present), which also fits the earlier finding that more
ranker capacity hurt S2. Item 3 is therefore re-scoped from "introduce simulation" to **"scale the
simulation"** (3.1 with N ≈ 10k).

**Dependency found:** molecules added to ranker training must be outside the spectrum model's training
set, otherwise their spectral features are memorised and leak. The public core solves this with a
fold-safe FPNet. Consequence for item 1.8: hold out a dedicated structure fold (the 3.1 simulation set)
from spectrum-model training, alongside the CV structures already excluded.

Risks: a simulation distribution unlike the test (enveda-180 is synthetic drug-like); feature generation
is RAM-heavy on the 15 GB machine.

## Item 4: documentation-free second engine and RRF

Composition of validated parts only: a ranker without documentation features, using item 1's model,
item 2's similarities and item 3's training rows. Public evidence: Engine 2 fusion +0.015 (FS 21),
metric-identity fusion with ICE fallback +0.018 (FS 43), rank-2 insert +0.002.

| # | Step | Verification |
|---|---|---|
| 4.1 | Train the documentation-free engine | standalone calibrated CV |
| 4.2 | Error correlation with the main engine (molecules where exactly one engine has the answer in its top k) | diagnostic; explains whether RRF can help (our earlier RRF was neutral, likely because the doc-free ranker shared all other features) |
| 4.3 | RRF over metric identities, `1/(3 + r1) + w/(3 + r2)`, weight sweep | calibrated CV |
| 4.4 | Rank-2 insert of the second engine's leader, separately | calibrated CV |
| 4.5 | Probe | gate 3 |

## Item 5: rest of the forward-model path (fill work)

Current: GLACIER within formula on [M+H]+ covered about half the molecules (≈ +0.004).

| # | Step | Verification |
|---|---|---|
| 5.1 | Adduct-specific charge carriers in `casmi.fragments` (Na, K, NH4, formate, Cl) | fragment-rerank CV, low-doc band |
| 5.2 | GLACIER proxies for molecules without [M+H]+ ([M+NH4]+ and [M−H2O+H]+ relabelled, peaks above the new precursor removed) | coverage and calibrated CV within formula |
| 5.3 | Fallbacks: ICEBERG where GLACIER does not score; MetFrag gap term where neither does | calibrated CV |

Order: 5.1 first (cheap, CPU). 5.2-5.3 depend on a fresh GLACIER/ICEBERG scoring run (local GPU or RunPod)
and are reconsidered after item 1, since a better spectrum model changes the within-formula disorder.

## Item 6: candidate universe (low priority)

Public pool: train ∪ COCONUT (710k) plus ChEBI / LIPID MAPS (98k) and PubChemLite (386k); claimed value
+0.001 to +0.004. Our recall is not the bottleneck (cap loss 0.9%; 14,644 COCONUT structures missing,
95% undocumented). Revisit only if a class-3 or pool-based channel needs it. Licences: download from the
primary sources (COCONUT CC0, ChEBI and LIPID MAPS CC BY 4.0).

## Item 7: overlays from 0.465 to 0.498 (after the core)

| Overlay | Claimed LB | Note |
|---|---|---|
| External-library rank-1 overlay | +0.007 | needs a licence-clean external library (no NIST-derived records); fill work candidate |
| APRIOR (adduct-pattern prior, ranks 2-25) | +0.003 | cheap; trained on train.parquet adduct patterns; rank 1 must stay untouched (rank-1 variant −0.039) |
| UNIQ (one structure as rank 1 for one molecule) | +0.000 | tie; skip |
| Network, FR, P5, neural RRF | ~+0.002 each | built on the public core's components; reconsider after item 4 |

These are cheap rules whose value depends on the core underneath, so they are applied last; the
external-library overlay and APRIOR can be tried earlier as fill work.

## Results log

| Date | Step | Result | Decision |
|---|---|---|---|
| 2026-11-23 | 1.1 target | 10,407 raw bits; min freq 0.005 / max 0.99 keeps 6,921 (FPNet 6,930). Mean 637 on-bits per structure, 486 of them RDKit path (loss balance to check in 1.3). Same-formula structures with an identical fingerprint: 1.06% vs 1.81% for Morgan-2048. 641 structures/s per core → ~12-15 min for 1.9M candidates on 4 Kaggle cores. | keep 0.005 / 0.99; `results/mfp_target.json` |
| 2026-11-24 | 1.3 target ablation | fpdual v2 recipe (5 epochs, same-mass decoys, no bank), only the fingerprint changed to multifp; RunPod 4090, 3.9 min training. specval emb MRR, e4 vs fpdual_v2_e4 / fpdual_iso_e4: holdout 0.279 / 0.296 → **0.330**; holdout within formula 0.315 / 0.338 → **0.364**; np 0.308 / 0.325 → **0.347**; np within formula 0.323 / 0.347 → **0.361**. Tanimoto MRR unchanged (holdout 0.157 → 0.155); logit-sum 0.118 → 0.132. | gate passed (+0.034 holdout over iso, threshold +0.02): continue; next 1.9 (ranker features, calibrated CV) before the transformer |
| 2026-11-24 | 1.9 pipeline (mfp_e4 + its OOF ranker + fragments w 0.6) | OOF gate off: S1 0.728, S2 0.607 (v1 0.590, iso 0.599). Calibrated CV: v1 0.316, iso 0.323, **mfp 0.325**; mfp − v1 +0.010 [+0.005, +0.015]; mfp − iso +0.002 [−0.004, +0.008]. Spectral +0.034 over iso shrinks to +0.002 through the ranker (gap/rank features of tani and emb already exist). | gate 2 passed vs deployed, not vs iso; diagnose where the ranker loses the spectral gain before more model work |
| 2026-11-24 | dilution diagnosis (`diagnose_spectral_dilution.py`, `ranker_churn.py`) | Holdout S2 by answer documentation rank (1 / 2-10 / 11-100 / >100): embedding gain mfp − v1 +0.089 / +0.055 / +0.086 / +0.053; ranker gain 0.000 / +0.030 / +0.024 / +0.012 (overall +0.069 → +0.017, ~25% transfer; doc-rank-1 bucket already at 0.966). In the >100 bucket the ranker (0.185) adds little over the embedding alone (0.154). Doc-free rankers transfer similarly (+0.022; S2 0.440 → 0.462; calibrated 0.275 → 0.288), so documentation dominance is not the main cause. Of 54 molecules the mfp embedding solves but its ranker does not, the ranker's top is better documented in 83% (doc-free ranker: 72 such molecules, 36%). Seed control: the same v1 ranker with LightGBM seeds 1 and 2 moves ~50 molecules into and ~55 out of rank 1 (mean abs dRR 0.042, MRR 0.584-0.590); a model swap moves ~110 in / ~90 out (abs dRR 0.085). About half of the churn is ranker training noise. | spectral gains transfer at ~25-30%; ranker variance is large: try seed bagging (cheap), then item 3 (more training molecules) and item 2 (low-doc evidence) before the transformer |
| 2026-11-24 | ranker seed bagging (5 LightGBM seeds, mean score) | calibrated CV: mfp 0.325 -> **0.330** (vs iso +0.006 [+0.001, +0.012]); iso 0.323 -> 0.323. Kaggle probe v9 (mfp_e4 + bag): **LB 0.331** (tag `sub/2026-11-24-mfp-bag`). | merged to `main`; bag rankers from now on |
| 2026-11-24 | item 3.1: simulation shards (`make_sim_split.py`, 4 x 750 structures outside the CV splits; fold-out model `fpdual_mfpfo` trained without them) | fold-out model is weaker on holdout specval (0.306 vs 0.330; the sim structures carry 5% of the training spectra). At that fixed model, adding 3 shards (~2,000 molecules, 1.97M rows) to ranker training: S2 0.608 -> 0.629, S1 0.736 -> 0.728; calibrated CV 0.327 -> **0.337**, +0.010 [+0.007, +0.014]; vs the LB 0.331 system +0.007 [+0.003, +0.012]. 4 shards: 0.336 (flat). Ranker trained on fold-out features but scored with mfp_e4 features: 0.338 (tie), so the feature shift does not hurt. | gate 2 passed; probe v10 submitted |
| 2026-11-25 | item 2.1-2.4: Flash entropy (`ms_entropy` 1.5.3, Apache-2.0), chunked index (positive 1.9M spectra, 7.9 GB peak), search cache for all CV and sim splits (`build_entropy_cache.py`, ~1.5 h) | standalone holdout MRR: library S1 `cos` 0.714 -> `ent_max` 0.748 (+0.034); analogs S2 `ana_w` 0.226 -> `eana_w6` 0.303 (+0.077); same direction on np_examples and all 4 sim shards. S1 analog lists first excluded the query's own structure (unlike test time); fixed by pooling the window rows (`426c85f`). | gate 1 passed |
| 2026-11-25 | item 2.5: ranker with entropy features (5-seed bag, same flags as the 0.352 reference; bag rerun reproduces its per-molecule RR exactly) | calibrated CV at frag w 0.3: ref 0.352; **all 0.363, +0.011 [+0.007, +0.015]**; library only 0.355 [+0.001, +0.006]; analogs only 0.360 [+0.004, +0.012]. Plain OOF S1 0.740 -> 0.771, S2 0.650 -> 0.670. | gate 2 passed; next 2.6 (Kaggle predictor) |
| 2026-11-25 | item 2.6: entropy stage in `kaggle/predict_v2.py` (shared code with CV), deployment bag `ranker_mfpabo2sim3ent_all_s0-4`, ms_entropy cp312 + cp313 wheels (the Kaggle image is Python 3.13) | local parity on np_examples S2 pseudo-comp: `ent_*` and `eana_best` identical on 893,281 rows; `eana_max/w3/w6` differ on ~1.5% of rows (kernel keeps 2,000 analog rows per query, CV 500), with identical MRR through the bag (0.9760 both). Entropy stage 451 s for 1,184 spectra, peak RSS 9.8 GB, whole run 21.5 min. | code dataset uploaded; probe kernel v13 pushed 19:07 |
| 2026-11-25 | item 2.7: probe v13 (v12 + entropy library and analog features) | **LB 0.373** vs 0.354 (v12): +0.019, above the calibrated CV gain (+0.011). Merged to `main`, tag `sub/2026-11-25-entropy` | gate 3 passed; next Engine 2 port |
