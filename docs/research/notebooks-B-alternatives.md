# Notebooks B: "alternative" approaches (analog propagation, neural RRF, ICEBERG, dual-neural)

Analysed 2026-11-19. Sources: `ref/notebooks/<slug>/*.ipynb` (code extracted, embedded base64 notebooks decoded), plus `kaggle datasets files` and small README/config/audit files of the attached datasets and the `popwenman/casmi26-scorer-train-v80` kernel source.

## Headline: they are not separate lineages

Three of the four notebooks (`analog-propagation`, `pubchem-neural025`, `0-492-dual-neural`) embed the **same** base64 notebook `frozen_0465.ipynb`, which is Dmitrii Gluzdov's "Data Behind Spectra to Structures" v16 (canqiang E006 + Ahmed Berat Özer v4 engines). The SHA differs only by a Python 3.13/GPU-assert patch (diff of decoded cells 797, 802). `saddamaditya/…iceberg-sota` is the older E004/E006 reproduction of the same engines (0.441 era). So this group is the mainline at different depths of post-processing. The "analog propagation" in the title is now just one channel inside it: since v45 prvsiyan's notebook runs alex chilton's / guhongbin's 0.487 code line for line (md cell 0, cell 4).

## 1. Pipeline stages

| Stage | Where | What it does |
|---|---|---|
| Engine 1 (main) | frozen FCELL 36-39 | Pool of 710,701 structures (train plus COCONUT) at ±10 ppm (30 ppm fallback), plus structures **generated from spectral analogues** (`EngineCfg(generate=True)`, code in `ahmedberatozer/casmi26-v4b-models`). FPNet full1 (6,930-bit fingerprint) and 4 LightGBM boosters, then `z(ranker)+0.15·pop` on pool rows only. Generated rows keep their slots (FCELL 37: "+0.010 LB"). |
| PubChem channel | FCELL 34 / CORE | 105.9M PubChem rows sorted by mass. FPNet A+B + fold-safe FPNet `z_AB+0.5·z_fold0`, ranked by `S=z(fp)+0.15·pop` + bonuses (spectral-library depositor +0.5, NP +1.0, 0.5·ln(1+LOTUS refs), 0.5·ln(1+synonyms)). |
| Engine 2 | `eng/pv.py`, `casmi_engine.py` | prvsiyan's analog propagation over train, COCONUT, ChEBI/LIPID MAPS and PubChemLite. Library entropy similarity, shifted search, 31 + block features, two HistGB rankers. |
| Merge | FCELL 43-49 | If lib_max < 0.9, PubChem proposals go in at slots 2,4,…,10 (Δ>600) or 4,8,…,20. Rank-1 promotion if Δ>150 or (S>6 and pop≥5). RRF fusion `1/(3+r_main)+0.6/(3+r_eng2)`, top 40, after metric-identity (tautomer IK14) dedup. |
| Forward models | FCELL 41, 52 | Same-formula groups of the top 40 re-scored with `z(score)+1.0·z(ICEBERG)+1.0·z(GLACIER)`. GLACIER on [M+H]+ only ("+0.006"), with [M+NH4]+/[M-H2O+H]+ proxies. MetFrag-lite fragment gap where neither model scores. Engine-2 leader forced to rank 2. DreaMS mass-matched fill. |
| Neural RRF (sanpier) | `submission.py`, `ranking.rrf_order` | Re-orders the final 25 by `1/(3+b)+w/(3+n)`. w=0.25 gives the 0.466 LB; the downloaded version runs w=0.15 (cell 1), which has no score. |
| Leader-safe consensus + layers (prvsiyan v47 / ozertuu) | cells 12-22 / 14-39 | Two neural scorers z-averaged. Rank 1 at w_top=0.25, ranks 2-25 at w_mid=0.75. Fragment check (Spectral Parallax) may move the leader. Doc prior on ranks 2-25. timsTOF mass prior. IK14 dedup and fills. External-library rank-1 overlay. ozertuu adds test-network propagation, train re-retrieval, rank-2 hedge, FR 3-25 and the P5 tail. |

## 2. Candidate sources (dataset_sources)

| Dataset | Holds | Licence (stated) |
|---|---|---|
| dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets | 16 folders: engines, FPNet/LightGBM weights, 710k pool, PubChemLite, ChEBI/LIPID MAPS | CC BY-NC-SA 4.0, per-folder notices |
| dmitriigluzdov/casmi26-pubchem-popularity-prior | PubChem tier (105.9M, plus 36k delta and 11k post-snapshot), pop = ln(1+SID)+ln(1+PMID), depositor flags, LOTUS refs | "Other" (NCBI policy; NPAtlas CC BY-NC) |
| dmitriigluzdov/…-knowledge-table | LOTUS+NPAtlas 153,964 NPs, 751 external MassBank/MoNA/GNPS spectra | LOTUS CC BY, NPAtlas CC BY-NC |
| dmitriigluzdov/…-panel-benchmark | 250 `enveda-np-examples` molecules with cached candidates, identity/scaffold folds | competition terms |
| dmitriigluzdov/casmi26-fold-safe-fpnet | FPNet trained without fold 0 and the panel | competition terms / Apache-2.0 |
| sanpier/casmi-spectrum-model-v1 | Contrastive spectrum↔fingerprint transformer, training kit | trained only on competition train |
| sanpier/catalogue-experiment-saner | 120-molecule replay, LightGBM combiners | attached, not read |
| samartalwar/…-massbankharmonized | 139,744 MassBank spectra, 20,204 structures | MassBank per-record terms |
| takumuhata/casmi26-extlib | GNPS+MassBank+MoNA merged ext library (ext_mz/ext_in [N,128]) | labelled CC0 (questionable for mixed-licence records) |
| taeyangg4/casmi26-extlib-gnps-full (ozertuu) | 198,581 spectra / 147k structures, mostly MULTIPLEX-SYNTHESIS-LIBRARY | BUILD.json, no licence |
| qwertykeypadapple/casmi26-lotus-candidates | 149,983 LOTUS IK14 structures | CC0 |
| agentili/fr-reranker-blend, taeyangg4/fr3to25-clean | FRNet weights (agentili: unknown training data; taeyangg4: own retrain on competition train) | not stated / own |
| ahmedberatozer/casmi26-iceberg, -glacier (ICEBERG nb) | ms-pred ICEBERG 2.1 and GLACIER **MassSpecGym** checkpoints | MIT |
| hengck23 DreaMS, prvsiyan COCONUT/ChEBI, megayak sim rows | fill candidates, Engine-2 catalogues, ranker training rows | CC BY-NC-SA etc. |

Candidates come from mass windows on the pool, PubChem, COCONUT, LOTUS, ChEBI/LIPID MAPS and PubChemLite, **plus analogue-derived generation**. Generation is the only route to class 3 (not in PubChem).

## 3. Ranking

- **Analog propagation** (`pv.py` l.105-140, `casmi_engine.analog_search`): every reference whose neutral mass is within ±200 Da is scored by entropy similarity, taking the max of unshifted and shifted-by-Δprecursor (modified-cosine idea). Top 80 analogues. Candidate features are `max Tanimoto·sim^3`, `sim^6`, top-analog Tanimoto, and agreement with FPNet logits (31 features, `rank_features`).
- **Rankers trained on simulated novelty**: HistGB rankers on `rank_train.npz`, with weights by M flag (class-1 sim vs class-2 sim) at priors (0.30, 0.60) × 4 seeds (`fit_pv_rankers`). Our probe says class 1 is only ~17-21% of the test, which argues for raising the class-2/3 weight.
- **Neural scorer** (sanpier v1): 3-layer transformer over 96 peaks with metadata and adduct embedding, contrastive against an MLP over 2048-bit fingerprints (16 hard negatives) plus an auxiliary fingerprint head. Score = `cos/0.1 + 2·fp_overlap`, **mean over all of a molecule's spectra**. Trained from random init on train.parquet only; random-holdout diagnostic MRR 0.484 on 256 candidates (`training_result.json`). popwenman v80 is the same kit at 80 epochs. The ensemble is `0.5·z(public)+0.5·z(v80)`, and replacing instead of ensembling scored 0.460.
- **ICEBERG/GLACIER**: `ice_ex_mean` = mean entropy similarity over covered spectra, with predictions per 5 eV CE bucket. Weights are the **MassSpecGym msg_all** checkpoints (MassBank/MoNA/GNPS), **not NIST20** (dataset LICENSE-NOTICE and MANIFEST).
- **Tail filling**: in-pool backfill, then outsider candidates by neural score, then LOTUS within 15 ppm, then the old lists; DreaMS mass fill in the frozen pipeline; P5 generated Engine-1 rows at ranks ≥3.

## 4. Validation and magic constants

Almost every post-0.465 knob was tuned on the public LB (~124 molecules, where one 2→1 move is worth ~0.004). The notebooks say so themselves: ozertuu md cell 2 is a whole table of single-knob board runs. Offline evidence is thin. Dmitri's 250-molecule panel is in-sample ("thresholds chosen on these molecules", and the rankers may have seen them). sanpier uses a random, non-scaffold holdout and a 30-query test. prvsiyan's FR pools gave +0.012-0.014 offline but -0.001 on the LB.

Constants flagged: w_top 0.25 / w_mid 0.75; RRF offset 3; ICE_LAM=GL_LAM=1.0; Δ>150, S>6&pop≥5, REL_TH 600, LIB_TAU 0.9; pop weight 0.15, bonuses 0.5/1.0; POP_W=SPEC_W=NP_W 0.12, LIB_HIT_GATE 0.78; MASS_CENTER −1.5 ppm, FREE 3, FULL 8, W 0.15, LEAD_OFF 5; extlib TAU 0.80 (comment says 0.85), K≥4 peaks; NP_PROMO_MARGIN 0.048; fragment shields (margin 0.095, votes 0.75, nmargin 0.23); network λ 0.35 (the offline panel was *negative* at 0.25: −0.0033); FR W 3.0; train re-retrieval cos ≥0.98/0.995.

## 5. Claimed numbers

| Notebook | Claim |
|---|---|
| pubchem-neural025 | 0.466 at w=0.25 over the 0.465 baseline. The shipped version (w=0.15) is unscored. |
| analog-propagation | v47 0.487; v48 + FRNet 0.486; earlier own pipeline v45 0.476. Neural RRF/consensus ladder: 0.465→0.466→0.468→0.472→0.477. |
| 0-492 dual-neural | Title 0.492+, header "0.498+", but the documented board table tops out at **0.484** (extlib TAU 0.85→0.80: 0.478→0.484). Dual-neural +0.001. Retrained FPNet swaps lost on 7/7 board runs. Network, train-retrieval, hedge, FR3-25 and P5 have no isolated LB numbers. |
| iceberg-sota | Body says "Verified LB 0.441". GLACIER [M+H]+ only +0.006; ICE fallback +0.005; MetFrag-lite +0.001. |

## 6. Compliance

- **NIST weights**: none found. ICEBERG and GLACIER are MassSpecGym-trained, and FPNet, rankers, neural and FR are trained on competition train.
- **Grey areas**: (a) the PubChem "spectral-library depositor" bonus counts the NIST MS Data Center as a depositor, which makes it NIST-derived metadata. (b) taeyangg4 GNPS-full contains 117 `GNPS-NIST14-MATCHES` spectra. (c) takumuhata extlib labels GNPS/MoNA records CC0 and may contain the same library; this was not verified without downloading.
- **agentili FRNet**: training data undisclosed (prvsiyan cell 3), so avoid it. taeyangg4's retrain ships its script and provenance.
- **Visible test.parquet**: only used for a md5-based smoke switch (FCELL 30). No label exploitation. The train re-retrieval overlay would trivially "solve" the visible test, but it only fires on hidden data.
- **Licensing**: everything carries NC terms (competition data CC BY-NC, NPAtlas CC BY-NC, CC BY-NC-SA asset bundle). Acceptable.

## 7. What differs from "library search + PubChem by mass", and what to reuse

1. **Shifted-spectrum analogue search plus structure generation from analogue parents.** This is the only mechanism here that can hit class 3. P5 "transformable first" (mass gap explained by a known transform combination) is a cheap recall knob.
2. **Rankers trained on simulated novelty mixtures** (class-1 vs reference-removed rows, prior-weighted). We should retune the mixture to our ~20% class-1 estimate instead of 0.30/0.60.
3. **Same-formula forward-model re-scoring** with MassSpecGym ICEBERG/GLACIER (NIST-clean), z-fused, restricted to [M+H]+ with adduct proxies. This is the main isomer discriminator.
4. **Rank-1 conservatism**: neural evidence moves ranks 2-25 freely (w 0.75) but rank 1 only weakly. Every board run that let a model move rank 1 more lost 0.02-0.11.
5. **External-library rank-1 promotion** (cosine ≥0.80, ≥4 peaks, ±10 ppm, skipped if lib_max ≥0.9): +0.006, aimed directly at class 1.
6. **timsTOF mass-accuracy prior** (centre −1.5 ppm): cheap and physically grounded. Re-measure it on train timsTOF rows ourselves.
7. **Documentation prior**: panel 0.512→0.951, but the panel is 249/250 COCONUT. It helps class 2 and hurts class 3, so gate it by predicted novelty.

## Top 5 findings

1. **No independent lineage.** Three of the four notebooks run the identical frozen 0.465 Gluzdov/E006 pipeline (base64-embedded) plus post-hoc reorderings, and the fourth is its 0.441 ancestor. The best documented board gain over 0.465 is about +0.02, made of single-molecule-scale knob tweaks on ~124 public molecules.
2. **ICEBERG/GLACIER weights are MassSpecGym checkpoints, not NIST.** They are safe to reuse, and same-formula forward-model re-scoring with GLACIER on [M+H]+ only is one of the few gains that is mechanistic rather than tuned.
3. **Analogue propagation + generation is the only class-3 path, and the rankers are trained on class-1/class-2 simulation mixes.** Given our probe (class 1 ≈ 17-21%), re-weighting that mixture and widening generation is the clearest lever this group suggests.
4. **Leave rank 1 alone.** Rank-1 decisions dominate. Neural or reranker models help on ranks 2-25 but lose 0.02-0.11 when allowed to move the leader, and offline gains (FR +0.013, retrained FPNet +26% Tanimoto) did not transfer. Only a high-precision external-library hit (cosine ≥0.80) or a large fingerprint margin earned rank 1.
5. **Compliance is mostly clean but has grey spots.** Watch the PubChem "NIST MSDC depositor" bonus, the GNPS-NIST14-MATCHES records in the GNPS ext libraries, the "CC0" relabelling of mixed-licence GNPS/MoNA data, and agentili's FRNet with undisclosed training data. Use the retrained taeyangg4 FR or our own instead.
