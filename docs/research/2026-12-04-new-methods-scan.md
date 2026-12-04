# New-methods scan of public notebooks (2026-12-04)

Scope: the notebooks in `ref/nb_1204/`, the two hukumjailer upstream kernels (pulled), their output JSON
reports (via `kaggle kernels output --file-pattern json`), and 4 more recent kernels from the competition
list (knightfork x2, mathleteutd forward-model isomers, listenj w4perm). Checked against
`2026-12-02-gap-plan.md`, `2026-12-03-pub517-prize-audit.md` and `synthesis.md`.

## 1. Most of it is the same lineage
Every notebook titled 0.517-0.526 (kozykappa AS355, panyizhou aprior/fclc/an2/nlc, apex-526 "FACS",
ozertuu dual-neural and from-peaks, evenda nextgen, listenj w4perm, mathleteutd) embeds the same frozen
core plus V66AG plus overlays. What they add: NLC (neutral-loss consistency), formula-consensus overlay,
the GLACIER input policy (AS355 = include [M+Na]+), FACS (another fixed-weight consensus of neural +
analog scores on ranks 2-25), W4PERM (a permutation of the existing 25), and AN2 (below). The
dateCreated list for the last 36 h is ~60 `exp4xx`/`v11x` forks that differ by one knob.

The 78-arm notebook (alexchilton) gives the best noise estimate we have: on a fixed base, 5 of 78
one-knob arms gained more than +0.002, the largest was +0.006, and 42 lost. That spread fits a
zero-mean null with a negative tail. One public molecule moving from rank 2 to rank 1 is worth about
0.004. **0.520 -> 0.521 (AS355) and the "0.525/0.526" titles are noise.** The same author also
reports that the dennis6886 notebook scored 0.497 twice on their account, against 0.515 on its page,
because of wall-clock stage skipping. That matches our own 0.497 arm and is a reproducibility trap,
not a method effect. Gold line 0.535, leader 0.573.

Not new: knightfork "validation lies" (group split by ik14, which we already do) and "recall and
annotation-noise ceiling" (about 3% of train structures have shifted precursor annotations, which is
a train-side issue).

## 2. Genuinely new methods

### 2a. hukumjailer timsTOF/NP GLACIER fine-tune (`casmi26-timstof-glacier-fold0-np`)
- **What:** fine-tunes the MassSpecGym GLACIER (the `ahmedberatozer/casmi26-glacier` gl_runner
  checkpoint, 15.1M params) on **all** non-NIST positive train spectra, not only e180. Each molecule
  is capped at 12 spectra (860k spectra, 199k molecules). [M+NH4]+ and [M-H2O+H]+ are relabelled to
  [M+H]+ proxies, the same as the frozen core's H1N1 policy. Batches are sampled 55% NP / 45% other.
  The loss is entropy+cosine spectrum loss plus a **same-formula isomer contrastive loss** (2 train-fold
  isomer decoys, tau 0.1, weight 0.35). LR is low (1.8e-5 graph, 9e-5 intensity head), with 15 epochs
  and "best" selected on validation. Identity-disjoint folds come from
  `dmitriigluzdov/casmi26-identity-disjoint-validation-folds`, with fold 0 held out. T4 runtime 3.7 h.
- **Numbers** (`training_result.json`): validation is 500 fold-0 NP molecules, each with the truth plus
  up to 9 random same-formula isomers from the 277k-structure pool, scored by gl_runner entropy
  similarity. Isomer MRR goes from 0.759 (pretrained) to 0.783 (best, epoch 5), and R@1 from 0.624 to
  0.658. Every epoch from 1 to 15 is between 0.766 and 0.783, so the gain is consistent and not one
  lucky epoch. Picking the best epoch on the validation set inflates the number by about 0.005, so the
  honest gain is about +0.015 to +0.02 MRR. Caveats: the decoys are random isomers (easier than
  PubChem neighbours), and the pretrained baseline has probably seen many of these molecules
  (MassSpecGym).
- **Why it matters for us:** this is the counterexample to our Track B. Our ICEBERG fine-tune used
  e180-only data and a plain spectrum loss, and it lost NP isomer ranking through forgetting. This
  recipe mixes in the NP libraries and trains the ranking objective directly.
- **Prize:** public code (kernel), competition train.parquet (it asserts that no `ingest_lib` contains
  "nist") and the MIT GLACIER base. Eligible, with the same GLACIER-provenance caveat as in the pub514
  audit. It is better to retrain it ourselves on all folds than to ship their fold-0 checkpoint.
- **Plug-in:** the checkpoint is a drop-in for `gl_runner.py --ckpt`. In pub517 the ICE+GL fusion runs
  in an overlay cell outside the frozen core, so the swap is one path.

### 2b. hukumjailer Phase-4 OOF meta-ranker (`casmi26-phase4-oof-meta-ranker`)
- **What:** this is a training-only notebook. It has no inference path and no LB score. For 501 fold-0
  NP queries it builds a ±15 ppm pool from the NP knowledge table (483k) plus fold structures, keeps
  the top 40 by DreaMS-GINE, and runs pretrained GLACIER and the fine-tuned GLACIER from 2a on the top
  25. It adds 9 "MAGMa-6+" fragment features (pure RDKit bond-break coverage and penalties), mass error,
  in_lotus/in_npatlas and log n_references/n_organisms. On 30 features it fits a LightGBM lambdarank
  (truncation 25, nested 5-fold GroupKFold by scaffold, early stopping on a custom MRR@25).
- **Numbers** (`ablation_report.json`, all scaled by 89% top-40 recall): DreaMS-GINE alone 0.455;
  pretrained GLACIER alone 0.516; **fine-tuned GLACIER alone 0.548**; MAGMa coverage alone 0.311;
  **LGBM 0.662** (R@1 0.565). Top features by gain: DreaMS-GINE diff-to-top1, GLACIER-ft z,
  GLACIER-ft diff-to-top1, then n_references. Caveats: early stopping runs on the validation fold of
  each nested split (best_iter ranges from 18 to 315, and fold MRR from 0.68 to 0.80), so the number is
  optimistic by perhaps 0.01 to 0.02. The pool is theirs, not the competition pipeline's.
- **Read:** the 0.662 is not above our Engine 2 on NP splits (np S2 0.67, gap plan). The useful finding
  is narrower: **fine-tuned forward-model similarity is the strongest single channel for NP isomers,
  and putting it into a learned ranker as features (z, diff-to-top1, ft-minus-pre) adds a lot over
  each signal alone.** Our stack uses ICE+GL only as a fixed-lambda post-hoc reorder (0.5/0.5).
- **Prize:** all inputs are public (folds, NP table, GLACIER). Eligible.

### 2c. hukumjailer DreaMS v2 / DreaMS-GINE dual encoders
DreaMS SSL backbone (Zenodo, CC-BY) with a 4263-bit multi-FP head, same-formula hard negatives and
(GINE) a zero-initialised 2D graph tower. Fold-0 retrieval MRR@25 over 2000 queries: v2 0.593,
GINE 0.642 (GINE starts at 0.623 from its warm start, so the graph tower adds about 0.02). This is the
same family as our own contrastive and fingerprint models, whose CV gains the ranker diluted, so it is
not a new direction. One detail is worth taking: they **subtract the electron mass (0.00055 Da) from
positive-mode e180 m/z** "so training spectra align with the electron-mass-corrected hidden test"
(they cite discussion 748882). That affects 888k spectra. Our code handles the electron mass only in
`abo/chem.py` formula arithmetic. See D4.

### 2d. AN2: analog rank-2 insert (ozertuu `0-509-...-dual-neural-physical-isomer`, cell 34)
On the 0.520 code, for molecules whose best direct library cosine is below 0.80, it puts the analog
channel's top structure (by V66AG LightGBM score >= -0.5, and only for the top 50% of eligible
molecules) at rank 2, before ICE+GL. Rank 1 is never touched. There is no LB number on the page. The
title "0.509+" is stale, and the "an2" forks from the last 24 h have no visible scores. This is a
class-3 knob. Prize status follows our analog-ranker refit (commit 7a17a5a), which is clean.

## 3. Directions for +0.02 in 10 days
None of these alone reliably gives +0.02. Gold (0.535) needs about +0.018 over 0.517, which is 4 to 5
public molecules moving 2 -> 1. The plan below ranks by expected value per day. D1 and D2 share one
pod session.

**D1. NP-contrastive GLACIER fine-tune swapped into ICE+GL (highest priority).**
- Mechanism: 92-96% of our wrong rank-1 answers are isomers of the truth (gap plan). GLACIER is one of
  the two scores that reorder them, and 2a shows +0.015 to +0.02 isomer MRR on held-out NP from the
  recipe our Track B lacked.
- Expected: +0.003 to +0.008 LB. The gain is diluted by the 0.5 lambda, the
  ICEBERG half and molecules without an [M+H]+ spectrum.
- Cost: 0.5 day plus about $2 of 4090 time (their T4 time was 3.7 h for 15 epochs; best is at epoch 5).
- Risk: their validation decoys are easier than PubChem isomers, and a full-fold refit loses the
  early-stopping signal (fix the epoch count from the fold run).
- Cheapest validation (about 2 h, no training): download their `glacier_timstof.pt`. 54 of our 250
  np_examples molecules are in their fold 0 (checked against `structures.parquet`). Score those
  clusters with `scripts/iceberg_score.py --model glacier` after adding a `--ckpt` option, then run
  `eval_iceberg_iso.py` against the MSG weights. 54 molecules give a weak signal. The decisive run is
  a retrain of their script on the pod with np_examples, holdout_2000 and the lib splits excluded, then
  evaluation on all 216 scorable np molecules, using the same table as Track B.

**D2. The same recipe on the ICEBERG intensity model (Track B, redone).**
- Mechanism: the loss in Track B came from forgetting on e180-only data. Use all-library data with NP
  oversampling, the isomer contrastive term on top of our existing contrastive intensity fine-tune,
  and a low LR.
- Expected: +0.002 to +0.005 on top of D1.
- Cost: 1 day. We already have the MAGMa labels for e180. NP-library spectra need labelling at about
  10 spectra/s, so cap them at about 30k.
- Risk: medium, because our own data already showed the failure mode once.
- Validation: identical to Track B's table, with a pass criterion of S1 and S2 delta >= the MSG
  baseline (+0.032 / +0.050).

**D3. A learned isomer-group ranker on forward-model features, replacing the fixed lambda.**
- Mechanism: 2b shows a learned combination of GL-ft, GL-pre, ICE, their within-group z and
  diff-to-top1, MAGMa-style coverage and n_references beats each signal by a wide margin. Our Track A
  failed because it re-weighted the same information. This feeds new information (D1/D2 scores) into
  the stage-2 vehicle we already built (`eval_isomer_stage2.py`), with its gate.
- Expected: +0.005 to +0.015 if rank 1 stays gated, which is the only part that can reach +0.02 in
  combination with D1.
- Cost: 1.5 days, since we already have the isomer clusters and the ICE/GL scorers.
- Risk: high on rank 1. Public history says learned rank-1 moves lose 0.02 to 0.11. Ship a ranks 2-25
  arm first, and allow rank 1 only if lib6 S1 does not drop.
- Cheapest validation: fit LGBM lambdarank with GroupKFold on the scored
  `isoclusters_np_examples` plus holdout clusters, using the features we already have (s1, ICE-MSG,
  GL-MSG, z, diff-to-top1). Compare with the fixed 0.5/0.5 reorder under a paired bootstrap. If it
  cannot beat the fixed reorder with the MSG scores, D1 scores will not rescue it.

**D4. Electron-mass audit of e180 m/z (cheap check, small upside).**
- Mechanism: if positive-mode e180 train spectra are about 0.00055 Da off the test calibration, every
  tight-tolerance match against e180-derived references is biased by about 1 ppm at 500 Da. That
  covers Engine 2 rows, analog neighbours, library hits and any <= 5 ppm or 0.005 Da fragment window.
  Wide-tolerance stages are unaffected.
- Expected: 0 to +0.004.
- Cost: 1 h to verify. Take the median of (precursor m/z minus formula-derived m/z) by `ingest_lib`
  and mode on train, and the same from test precursors against our rank-1 formulas. Read discussion
  748882.
- Act only if the offset is real and one of our matchers uses a tolerance below about 3 ppm.

**D5. AN2 as a cheap class-3 knob (optional, one LB slot).**
- Expected: about ±0.004. Our class-3 generator was flat before, and a rank-2 insert can at most turn
  a 0 into 0.5 while it pushes a possibly right rank 2 down.
- Validation: on the lib6/lib7 S2 splits (answer absent from the pool in 34% of cases), count analog
  top-1 hits against the rank-2 displacement losses on the rest, with our fold-safe analog ranker.
  Submit only if the offline net is clearly positive. Do not spend a final pick on it.

**Not recommended:** porting the DreaMS-GINE retriever (same family as our diluted contrastive models).
Also not recommended: rebuilding the full meta-ranker over the frozen core's outputs. That would need
the whole stack replayed on held-out molecules whose spectra are inside its libraries, which leaks and
cannot be done in 10 days. And not recommended: any further one-knob overlay arm (the 78-arm record).

## 4. Suggested order
Day 1: D4 check, the D1 cheap check and the D3 cheap check, all in parallel.
Days 2-3: the pod session with the D1 retrain (excluding our splits), the D1 evaluation and the D2
fine-tune.
Days 4-5: D3 with the D1/D2 features, then a ranks 2-25 arm on LB.
Days 6-8: full-fold refits, prize-variant packaging and one combined LB arm.
Days 9-10: final picks, with one candidate on the public 0.52 stack and one prize-eligible.

Files: notebooks and upstream kernels under `ref/nb_1204/` (new: `casmi26-timstof-glacier-fold0-np`,
`casmi26-dreams-v2-isomer-hardened-dual-encoder`, `casmi26-recall-and-the-annotation-noise-ceiling`,
`casmi26-candidate-pool-recall-and-mrr-metrics`, `casmi26-parent-spectra-forward-model-isomers`,
`casmi26-w4perm-r1-v1`).
