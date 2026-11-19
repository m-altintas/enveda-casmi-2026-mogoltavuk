# Notebooks group C: learned models (DreaMS, dual encoder, de novo)

Sources: `ref/notebooks/<slug>/` (.ipynb + kernel-metadata.json). Cell numbers are 0-based code/markdown cells. Small text files were pulled via the kaggle CLI (sanpier kit `config.json`/`model.py`/`features.py`/`train.py`/`data_audit.json`, hengck23 `dreams_minimal_model.py`, popwenman `casmi26-scorer-train-v80.py`). No weights were downloaded and nothing was run.

## Summary table

| | v151-dreams-r1 (moranzavdi) | wsp-cycle-7 dual encoder (kingdamon) | denovo tutorial (inversion) |
|---|---|---|---|
| Claimed LB | 0.488 (cell 0, sub 58314720) | none stated; base recipe is flexonafft v80 at 0.436 (cell 1) | none; outputs empty |
| What is learned | sanpier transformer dual encoder (contrastive + FP aux), retrained 80-epoch copy (v80), FPNets, LightGBM rankers, ICEBERG/GLACIER, DreaMS overlay | 1D-CNN binned-spectrum encoder + ECFP MLP encoder | Transformer encoder-decoder, spectrum to BPE SMILES |
| Does the learned part actually run? | sanpier scorer yes. **DreaMS overlay no**: missing reference file (see 3a) | **No**: checkpoint kernel is private and not attached, so the cell falls back | Yes, trains in session |
| Validation | public LB sweeps; offline panel often disagreed | none | 500-structure random holdout, top-1 exact/Tanimoto |
| Compliance | mostly competition-trained; DreaMS and ICEBERG provenance need checking | unknown weights (private trainer) | clean, competition data only |

---

## 1. casmi26-v151-dreams-r1 (moranzavdi)

**1. Pipeline.** The notebook re-runs analyticaobscura's *casmi-2026* (cell 0). Under it sits a stack of forks (cells 0–4, 10, 29):
1. A frozen 0.465 "v4g" pipeline, embedded as base64 (cell 12, `FROZEN_B64`, 59 cells). It contains Engine 1 (library search plus a 710,701-structure pool of training structures and COCONUT, scored by FPNet and a 4-booster LightGBM ranker), Engine 2 (COCONUT/ChEBI/LIPID MAPS/PubChemLite), a PubChem channel over 105.9M structures with a popularity prior, ICEBERG+GLACIER isomer re-scoring, and two-engine fusion (frozen cells 1, 9).
2. The neural scorer (`neural_scores.py`) runs over the final lists plus up to 20 outsiders. Fusion is leader-safe RRF: rank 1 uses `1/(3+b)+0.25/(3+n)`, ranks 2–25 use `w_mid=0.75` (cells 5, 10).
3. A fragment check (MetFrag-lite) is allowed to move only the leader, and only on the V2 order (cell 10).
4. Doc/NP/spectral priors on ranks 2–25 (`POP_W,SPEC_W,NP_W=0.12`), plus a timsTOF mass-ppm rank-1 rule (`V8='MASS'`, cells 5, 22–23).
5. N-1c: a test-set molecular-network rerank (cos ≥0.6, ≥6 peaks, λ 0.25; cell 24).
6. External-library rank-1 overlay (MassBank harmonized + Takumu Hata extlib, cos ≥0.80, ≥4 peaks; cell 25).
7. DreaMS expanded-reference overlay (cell 26).

**2. Candidates.** The pool is 710,701 structures (train + COCONUT). Further sources are PubChem by mass, COCONUT/ChEBI/LMSD/PubChemLite (Engine 2), external-library structures for rank 1, and a DreaMS-based retrieval from a 742,914-row embedded reference that adds up to 40 structures per molecule (`dre_k=40`, overlay source in cell 26).

**3a. DreaMS component.**
- Model: hengck23 `embedding_model_state_dict.pt`. Per `dreams_minimal_model.py` it is the released DreaMS embedding model: 7 layers, d_model 1024, 8 heads, 100 most intense peaks, max m/z 1000, and the precursor as a token. Inputs are peaks + precursor m/z only, with no formula, CE or adduct.
- Use: L2-normalised 1024-d embeddings of every test spectrum go into exact cosine search against `all_valid_new_fold0_excluded_embeddings.npy` (742,914 × 1024, about 3 GB, memory-mapped). Results are max-aggregated per structure and per molecule. Molecules with library match ≥0.9 are skipped (`lib_tau`). Hits need sim ≥0.8. The DreaMS list is RRF-merged into ranks 2–25 (`alpha=1.0`). Rank 1 changes only when the top-1 vs top-2 margin is ≥0.05 (`rank1_margin`).
- **It does not run in this version.** The cell needs `all_valid_new_fold0_excluded_embeddings.npy` and `repaired_reference_metadata.parquet` from a `casmi26-v46-dreams-expanded` dataset. That dataset is not in `dataset_sources`, and I checked all attached datasets' file lists, so the cell raises `FileNotFoundError`, which is caught ("original submission preserved"). The frozen pipeline's DreaMS mass-filler also looks for `dreams_np_mass.npy`, which is not attached either (frozen cell ~48). "dreams" in the title is therefore nominal. The 0.488 owes nothing to DreaMS.
- Cost if attached: encoding about 2k spectra with a ~100M model on a T4 takes a few minutes. Brute-force cosine over 743k×1024 in 4096-row chunks takes minutes.

**3b. The neural scorer that does run (sanpier/casmi-spectrum-model-v1, Apache-2.0 code).**
- Spectrum tower: a 3-layer pre-norm transformer (width 192, 6 heads). Each peak token is [m/z/1000, √I, log-intensity, (precursor−m/z)/1000] plus Fourier features, top 96 peaks. A CLS token carries metadata: precursor m/z, **collision energy**, CE-known flag, polarity, and an **adduct embedding** (11 classes).
- Molecule tower: MLP on 2048-bit Morgan r=2.
- Objective: InfoNCE (τ=0.1) over in-batch positives plus 16 **hard negatives per query, drawn from same-formula and nearest-mass structures**, plus a 0.5 × BCE fingerprint-prediction auxiliary loss (`train.py` l.109–128).
- Score: `cos/τ + 2.0·(predicted FP · candidate FP)/2048`, **averaged over all spectra of the molecule** (`neural_scores.py`).
- Data: competition train only. 2.43M spectra, 273,833 InChIKey14, `external_paths: []` (`data_audit.json`).
- Training: T4, 16 epochs × 500 steps; holdout and refit each budgeted at 3 h. popwenman's v80 copy runs 80 epochs (holdout 5 h, refit 6 h budget). Model is 11.9 MB, so inference is negligible.

**4. Fusion.** Learned scores enter only as ranks, through RRF with the pipeline rank. Rank 1 is protected (`w_top=0.25`), and rank 1 is otherwise moved only by gated rules (mass ppm, fragment check, extlib cos≥0.8, and DreaMS margin if it were attached). Aggregation over spectra is the mean of per-spectrum scores (sanpier) or max-cosine per structure (DreaMS).

**5. Validation.** Mostly tuned on the public LB (~125–130 molecules; one rank move ≈0.004, cell 29). The authors themselves note that offline panels mispredicted the board. The N-1c rerank measured −0.0033 offline but +0.001 on the board (cell 0). A retrained FPNet scored 26.5% better offline but lost in all 7 board swaps (cell 1). Run-to-run noise is about ±0.002 because of time guards (cell 0). The sanpier diagnostic MRR is 0.484 on a random (not scaffold-disjoint) holdout with 256 candidates (`training_result.json`, `data_audit.json`).

**6. Gains from learned parts** (all public LB):

| Change | LB |
|---|---|
| neural RRF at 0.25 | 0.465 → 0.466 |
| ranks 2–25 at 0.50 | → 0.468 |
| ranks 2–25 at 0.75 | → 0.472 |
| + own-trained second scorer, ensembled via z-score | 0.479 → 0.480 |
| own scorer *replacing* public | 0.460 |
| longer-trained model (40×2000 steps) | −0.019 (e3 vs e1) |
| learned isomer reranker (V8 RR) | −0.020 |
| NX isomer reranker | −0.058 |
| neural rank-1 weight 0.50 / 1.00 | 0.448 / 0.359 |

Net: the learned scorer is worth about +0.007 when it only reorders ranks 2–25. Letting it touch rank 1 is strongly negative.

**7. Compliance.**
- sanpier and FPNet are trained on competition data only (OK, CC BY-NC).
- DreaMS: pretrained on GeMS (MassIVE, public). The source of the *embedding* fine-tune in the released checkpoint is not stated in the README or docs. **Verify before use** that it was not fine-tuned with NIST20. hengck23 marks the dataset MIT.
- ICEBERG/GLACIER packages (ahmedberatozer datasets): ms-pred's public ICEBERG checkpoints are trained on NIST20 or NPLIB1. **Check which weights these are.** This is the biggest latent red flag in the whole v4g lineage.

## 2. casmi26-wsp-cycle-7-dual-encoder-inference (kingdamon)

**1–2. Pipeline and candidates.** Cells 1–30 are a reproduction of flexonafft v80 (public 0.436, cell 1): v4n engine (v4b models, FPNet full1, 711k pool, PubChem channel with popularity prior, ICEBERG/GLACIER, second engine with COCONUT/ChEBI/LMSD). Then come E006 (window-40 refusion with ICE fallback and a MetFrag-lite gap, cells 32–33), an Engine-2 "rank2" insertion (cell 34), and finally the dual-encoder rerank (cell 35).

**3. Model** (cell 35):
- Spectrum tower: the spectrum is binned to 2000 × 1 Da (max-pool, L2), then 4 parallel Conv1d branches (k=3,7,15,31), a fuse conv, AdaptiveAvgPool(64), an MLP to 256-d, a residual bottleneck, and an FP head (2048, sigmoid).
- Molecule tower: MLP on 2048-bit ECFP4.
- Inputs: peaks only. No precursor, formula, CE or adduct.
- Training: `logit_scale` init 1/0.065 implies CLIP-style InfoNCE. The FP head suggests an auxiliary FP loss.
- "WSP SVD Wiener shrinkage (gamma 0.05)" and the "OpenAI / MIT Weight-Space Programming" label are marketing. There is no such code in inference.
- **Training notebook:** `kingdamon/casmi26-cycle-7-wsp-gpu-trainer` ("84-hour progression", cell 0). `kernel_sources` is `["",""]`, i.e. private/inaccessible. It does not appear in `kaggle kernels list --user kingdamon` (one "[Private Notebook]" row), and the "registered model" `kingdamon/casmi26-wsp-spectrum-embedder` named in the Cycle-4 version returns "No models found". Training data, objective and licence **cannot be verified**.

**4. Fusion.** `1/sqrt(rank+1) + 0.28·cos`, plus +0.35 if a rank 2–4 same-formula isomer beats the leader's cosine by >0.12. That can easily overturn rank 1, which is the move the dreams-r1 evidence shows costs the most. Bugs:
- Only the **first spectrum** of each molecule is used (`spec_row.iloc[0]`).
- Candidates RDKit cannot parse are silently dropped from the list.

**Does it run?** `find_wsp_checkpoint()` finds nothing in the attached inputs, so the cell prints "fallback preserving baseline". The submission equals the v80+E006+rank2 pipeline.

**5–6.** No validation and no reported gain. **7.** Unknown-provenance weights. If they were attached, they could not be audited for NIST content. **Verdict: ignore.**

## 3. casmi-denovo-tutorial-notebook (inversion)

- **Origin.** Author `inversion` is a Kaggle staff account. The notebook is a generic tutorial (no datasets, plain competition paths, comments about Kaggle session limits), so it is almost certainly the official host/Kaggle starter for the de novo track.
- **1–3. Model.** Spectra are the top 127 peaks by intensity, with the precursor prepended at intensity 2.0 (cells 6–9). Peak embedding is sinusoidal per Voronov et al., in the style of MassGenie/Spec2Mol. The encoder is a 6-layer, 768-d transformer; the decoder is a 6-layer transformer over a BPE-512 SMILES vocabulary. Training is teacher-forced cross-entropy with AdamW 5e-5, 1 epoch, bf16 (cells 17–28).
- **Inputs.** Peaks and precursor only. No formula, adduct or CE.
- **Data.** `train.parquet` **excluding `ingest_lib=='enveda-180'`** (cell 6). Train is capped at 200k spectra (~22 min on a T4, 840 ms/step); the full ~1.39M spectra would take about 2.5 h per epoch.
- **Inference.** 25 multinomial samples per spectrum with no KV cache. Candidates are pooled across a molecule's spectra, deduplicated on IK14 and ranked by sequence log-prob (cell 32). This is cheap for about 2k test spectra.
- **4.** No library or mass fusion, and no formula/mass filter on generated SMILES. That is an obvious missing step.
- **5–6.** Validation is a 500-structure random holdout scored on top-1 exact match and Tanimoto. No outputs are saved. At this scale, expect near-zero exact matches. The notebook is a template, not a scorer.
- **7.** Clean.
- Notable: the host chose to hold out `enveda-180` from training. That library is plausibly the in-house set closest to the hidden timsTOF test, which makes it worth investigating as the validation domain.

## 8. How we could build a better learned scorer

**Data (all legal):**
- Competition train (2.43M spectra, 274k structures). Use `enveda-180` as a **domain-matched validation fold**.
- MassSpecGym (MIT): already embedded in the hengck23 dataset; raw data is public.
- MassBank / GNPS / MoNA (public; check per-record licence).
- Optional DreaMS GeMS pretraining weights, after checking the fine-tune provenance.

**Model recipe** (starting from the sanpier kit, which is Apache-2.0 and reproducible):
1. Keep CE + adduct + precursor conditioning, same-formula hard negatives and the FP auxiliary loss. The class-2/3 test set is decided almost entirely among isomers at fixed formula.
2. Add a **formula/subformula-annotated peak tokenizer** (MIST-style formula difference features, computed with our own code, so no MIST weights).
3. Initialise or distil from DreaMS-pretrained weights, if they turn out to be NIST-free.
4. Train against **candidate sets that match our real retrieval pools**: PubChem/COCONUT isomers by formula, not random training structures. This is the main reason the sanpier diagnostic MRR of 0.484 is optimistic.
5. Use a **scaffold- or IK14-disjoint split plus enveda-180 holdout** and select checkpoints on pipeline-level MRR. Several teams lost LB by selecting on intrinsic metrics.

**Compute:**
- sanpier-size (≤12 MB): about 3–6 h on a T4 for 16–80 epochs, so it fits our 30 h/week.
- A DreaMS-size encoder fine-tune (~100M params): about 10–20 A100-hours on RunPod.
- Inference for either is under 15 min of the 9 h budget.

**What would differentiate us:**
- Ensemble 2–3 independently trained scorers via z-score. The only learned gain on the board came this way.
- Apply them only to ranks 2–25 and to same-formula isomer groups, with rank 1 moved only under calibrated gates.
- Train a **novelty-class classifier** (class 1 / 2 / 3) to choose fusion weights per molecule. The test is about 80% class 2/3, where library hits are absent and the learned isomer ranking matters most.
- Finally, build the DreaMS 743k-reference retrieval ourselves from legal libraries. The public notebook references it but never actually runs it.

## Five most important findings

1. **Neither "learned" headline component runs.** In dreams-r1 the DreaMS overlay and the DreaMS mass-filler fail on missing files, and the exception is swallowed. The kingdamon dual encoder's checkpoint comes from a private, unattached trainer, so its cell falls back. Their scores (0.488; about 0.43–0.44) come from the shared v4g/v80 pipeline.
2. **The only learned scorer that measurably helps is sanpier's transformer dual encoder.** It is trained only on competition data with InfoNCE, same-formula hard negatives, an FP auxiliary loss and CE/adduct conditioning, and it is Apache-2.0. It adds about +0.007 LB, and only when it reorders ranks 2–25.
3. **Letting a learned model move rank 1 is costly.** Rank-1 weight 0.5 and 1.0 scored 0.448 and 0.359. Learned isomer rerankers cost 0.02–0.06. Better offline models (+26.5% Tanimoto, longer training) lost on the board. Selection must use pipeline-level, domain-matched validation.
4. **Compliance checks are still needed** for the DreaMS embedding-checkpoint fine-tune data and for the ICEBERG/GLACIER weights inside the v4g assets: ms-pred's public ICEBERG checkpoints are trained on NIST20 or NPLIB1, so check which ones these are. Most top public notebooks depend on both.
5. **The host's de novo tutorial excludes `enveda-180` from training.** That makes it a natural, domain-close validation set. The tutorial model itself (no formula filter, 1 epoch) is a template, not a competitive component. Our best opening is a sanpier-style scorer retrained on retrieval-realistic isomer negatives with formula-aware peak features, ensembled and gated by predicted novelty class.
