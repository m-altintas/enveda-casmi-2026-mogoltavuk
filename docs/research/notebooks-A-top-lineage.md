# Public notebooks, group A: the top public lineage (0.488 to 0.496)

Sources: `ref/notebooks/<slug>/` (ipynb + kernel-metadata.json). Cell numbers are 0-based over all cells. "Frozen" means the 0.465 pipeline that each notebook embeds as base64 (`FROZEN_B64`, cell 10 in the 0.495 notebook). I decoded it; the SHA-256 `d1e757c2…` is identical in all four notebooks.

## 0. Lineage (one pipeline, four wrappers)

All four notebooks run the same frozen 0.465 core: Dmitrii Gluzdov's "Data Behind Spectra to Structures", which is built on canqiang E006 and Ahmed Berat Özer's v4 engines. On top sit the same Spectral Parallax / busyaprime wrapper and Saner Turhaner's neural RRF. They differ only in the overlays appended at the end.

| notebook | base | what it adds | LB claim |
|---|---|---|---|
| alexchilton 0.488 | analyticaobscura casmi-2026 (= guhongbin v589 0.487 + N-1c network λ0.25) | nothing; verbatim run plus a history of failed knobs | 0.488 |
| alexchilton 0.495 (60 arms) | taeyangg4 0.495 (guhongbin v589 + GNPS extlib rebuild + FR 3-25 + P5 tail + N-1c D-L1 λ0.35) | nothing; verbatim run plus the 170-submission ablation | 0.495 |
| flexonafft anchored v18 | the same taeyangg4 0.495, code byte-identical except one constant | extlib `TAU` 0.80 → 0.75 (cell 21) | pending |
| heliosli 0.496 "public demo" | busyaprime 0.477 Variant M, with no extlib, network, FR or P5 | rr3 isomer reranker, p1 gate, CV-JOINT (disabled), M5 isomer duel, FRIGID de novo | 0.496 (private weights) |

The flexonafft vs 0.495 code diff (script-checked) is only `TAU = 0.80 → 0.75` and a re-encoded banner. The heliosli datasets hold **demo weights**. `README_PUBLIC_DEMO.md` in rr-v3, joint-ranker and frigid-e1 says: "original competition-trained weights are not included … not a reproduction package for the 0.494 leaderboard result". flexonafft's v15 withdrew those layers for the same reason (anchored cell 28).

## 1. Pipeline stages (0.495, the most complete)

1. **Frozen 0.465 core** (frozen md cell 19):
   - **Engine 1:** candidates within a 10 ppm neutral-mass window (30 ppm fallback) from the pool, plus analog-generated structures (6 parents, cap 150). Scored by FPNet "full1" and 4 LightGBM rankers, then re-ordered by `z(rank)+0.15·pop`.
   - **PubChem channel:** FPNet A+B + fold-safe FPNet, `S=z(fp)+0.15·pop` plus spectral-library, NP, LOTUS and synonym bonuses.
   - **Engine 2:** COCONUT, ChEBI, LIPID MAPS and PubChemLite, scored by 2 GBM rankers of depth 6.
   - **Merge:** gated PubChem merge (lib match < 0.9; promote to rank 1 if margin > 150 or `S>6 & pop≥5`), then RRF fusion of the engines.
   - **Final order:** top-40 re-ordered within formula by GLACIER, with ICEBERG and MetFrag-lite as fallbacks. Engine-2 leader at rank 2.
2. **Neural scorer:** Saner's `SpectrumCandidateModel`, CLIP-style spectrum↔fingerprint cosine plus an FP head (cell 10, `neural_scores.py`). It is ensembled `0.5·z(public)+0.5·z(popwenman v80 retrain)` (cell 13).
3. **Leader-safe consensus** (`consensus.py`): rank 1 = argmax `1/(3+b)+0.25/(3+n)`; ranks 2-25 use w_mid=0.75.
4. **Spectral Parallax fragment check** (untrained MetFrag-lite, cell 14). Only its rank-1 moves computed on the V2 order are kept ("Variant M", cell 19).
5. **Final layer** (cell 19): doc prior `POP_W=SPEC_W=NP_W=0.12` on ranks 2-25, `LIB_HIT_GATE 0.78`, InChIKey14 dedup, outsider fill. The v8 timsTOF mass prior (cells 17-21) uses `MASS_CENTER −1.5 ppm`, FREE 3, FULL 8, W 0.15, plus a rank-1 swap when the leader is >5 ppm off.
6. **N-1c D-L1 test-set network** (cell 23):
   - Edges: modified cosine ≥ 0.6 with ≥ 6 peaks.
   - Neighbour score: `Σcos⁴·Σw·Tanimoto` against each neighbour's top-5.
   - Re-sort: `z(−log rank)+0.35·z(net)`.
   - Additions: up to 5 train-consensus anchor nodes, mass-edit edge weights, two propagation steps, and the leader locked at rank 1.
7. **External library rank-1 overlay** (cell 24): sqrt-cosine ≥ `TAU 0.80`, ≥ 4 peaks, 10 ppm + 0.002 Da. Skipped if the pipeline's `library_max ≥ 0.90`. A hit is inserted at rank 1 even when it is not among the candidates.
8. **FR 3-25** (cell 28): FRNet fragment re-ranker (agentili architecture, taeyangg4 weights). Ranks 3-n re-ordered by `−rank+3.0·z`.
9. **P5 tail** (cell 30): Engine 1 rerun with "transformable-first" analog parents. New candidates are inserted at ranks ≥ 3.

0.488 has stages 1-5, plain N-1c λ0.25 (cell 24) and the overlay (cell 25), with no FR or P5. heliosli has stages 1-4. It then adds rr3 FREEZE (cell 24), p1 gate (25), CV-JOINT with thresholds 1e9, i.e. off (26), M5 swap (27), FRIGID insertion (28) and M5-B (29). FRIGID runs as a background process on the second T4 (cell 11).

## 2. Candidate sources

| dataset_source | holds | licence |
|---|---|---|
| dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets | engine code, FPNets, rankers, ICEBERG/GLACIER packages; pool of 710,701 rows (train + COCONUT); ChEBI, LIPID MAPS, PubChemLite (385,760) | CC BY-NC-SA, per-folder |
| dmitriigluzdov/casmi26-pubchem-popularity-prior | PubChem tier of 105.9 M structures sorted by mass, plus 36k + 11k supplements; pop = ln(1+SID)+ln(1+PMID); depositor flags | "Other" (NLM, LOTUS CC0, NPAtlas CC BY-NC) |
| dmitriigluzdov/casmi26-natural-product-knowledge-table | 153,964 LOTUS/NPAtlas NPs with NPClassifier classes; 751 external MassBank/MoNA/GNPS spectra | LOTUS CC BY, NPAtlas CC BY-NC |
| dmitriigluzdov/casmi26-natural-product-panel-benchmark | 250 `enveda-np-examples` molecules with cached candidates; identity and scaffold folds | competition terms |
| dmitriigluzdov/casmi26-fold-safe-fpnet | FPNet trained without fold 0 and without the panel | competition terms / Apache |
| sanpier/casmi-spectrum-model-v1 | neural scorer kit | CC BY-NC (comp data) |
| kernel popwenman/casmi26-scorer-train-v80 | retrained neural scorer (kernel output) | — |
| samartalwar/…massbankharmonized | MassBank spectra; `is_casmi_subset` rows dropped | — |
| takumuhata/casmi26-extlib (0.488 only) | external spectra, labelled "CC0" | CC0 |
| taeyangg4/casmi26-extlib-gnps-full | 198,581 spectra of 147,414 structures; **194,652 from GNPS MULTIPLEX-SYNTHESIS**; 128 peaks per spectrum | CC BY-NC-SA |
| taeyangg4/casmi26-fr3to25-clean | FRNet weights trained on comp train; negatives from public DBs | CC BY-NC-SA |
| heliosli/* (rr-v3, joint-ranker, rt-np, m5-v2d, pxv2-deploy, frigid-e1) | demo weights: GNN+transformer isomer reranker, LGBM lambdarank, contrastive spec↔struct retrieval ("RT"), ICEBERG-derived "ICE-T fullT", FRIGID (SAFE-GPT DLM, formula-conditioned generation) | CC BY-NC-SA / other |

Generation is mass/formula-window retrieval with three exceptions: analog modification (Engine 1, and P5 by re-ordering its parents), the extlib overlay (which can inject an out-of-list structure), and heliosli's FRIGID de novo generation (rank-2 insert when FP-sim ≥ 0.7 and ≤ 30 heavy atoms). Only FRIGID and analog generation can reach novelty class 3.

## 3. Ranking and aggregation

- **Spectra per molecule:** the neural score is the **mean over all spectra** of `cos/T + w·fp` (no adduct merge). Engines use per-spectrum library max and a majority adduct. GLACIER uses mean collision energy, with [M+H]+ proxies built from NH4 and water-loss spectra (frozen cell 41).
- **Fusion:** RRF with k=3 everywhere. Rank 1 is protected by design: w_top 0.25 means the neural model only flips a leader that sits at neural rank ≥ 18.
- **Tail:** InChIKey14 dedup plus scored outsider fill, P5 inserts and FR re-order.

## 4. Validation

There is no leak-free CV that is actually used for decisions.
- Dmitrii's panel is in-sample: thresholds were chosen on it, and full1 and the rankers may have seen it (frozen md cell 15).
- taeyangg4 says steps 2 and 5 "came from offline panels and were kept because they did not lose on the board" (0.495 cell 2).
- alexchilton says offline mispredicts the board. N-1c was −0.0033 offline yet +0.001 to +0.004 on the LB. Their own FPNet was 26.5% better in Tanimoto but lost all 7 board swaps (0.488 cell 1).
- heliosli **probes the public LB**: methane rank-1 decoys (`m5d1`, cell 29) and "ruler v3 layer estimate on the hidden blocks" (cell 26). The p1 gate is calibrated from that probing ("lowest-30% lists hold correct rank 1 22%, rest 56%", cell 25).

Magic constants tuned on the LB (each step ≈ 0.004 = one molecule moving rank 2→1 out of ~125):
- RRF k=3, w_top 0.25, w_mid 0.75
- POP/SPEC/NP_W 0.12, LIB_HIT_GATE 0.78
- extlib TAU 0.80, K 4, LIB_TAU 0.90
- N-1c λ0.35, τ0.6
- FR W=3.0
- mass prior −1.5/3/8/0.15
- M5 tau 3.376 and NP 5.0
- PubChem promotion S>6, pop≥5, margin 150

## 5. What the authors say moves the score

**Climb** (0.495 cell 31; 44 record steps, only 10 were their own changes):
- fusing with v4g/v4n engines: +0.03
- obstacledeveloper metric audit: +0.030
- flexonafft evidence gap: +0.006
- busyaprime merge: +0.005
- extlib TAU 0.85→0.80: +0.006
- N-1c λ0.25→0.35: +0.004
- taeyangg4 stack: +0.003

taeyangg4's own ladder (cell 2):

| step | change | LB |
|---|---|---|
| base | guhongbin v589 | 0.487 |
| 1 | GNPS extlib rebuild | 0.487 (0) |
| 2 | FR 3-25 | 0.488 (+0.001) |
| 3 | P5 tail | 0.490 (+0.002) |
| 4 | network | 0.494 (+0.004) |
| 5 | D-L1 | 0.495 (+0.001) |

Enveda-180 and "plus" library rows: 0.

**60 one-knob arms** (cell 31): 4 gains > +0.002, 20 ties, 34 losses.

| knob (base) | change | Δ |
|---|---|---|
| extlib overlay TAU (0.478) | 0.85→0.80 | **+0.006** |
| N-1c LAM (0.488) | 0.25→0.35 | +0.004 |
| w_top/w_mid (0.468) | 0.25/0.50→0.25/0.75 | +0.004 |
| engine-2 GBM depth (0.446) | 6→7 | +0.004 (but −0.006 on 3 other bases) |
| romanrozen V4 w_mid 1.0 | — | +0.002 |
| extlib TAU 0.80→0.75 / 0.85→0.90, K 4→3, LIB_TAU 0.90→0.95 | — | 0 |
| N-1c LAM 0.25→0.50 / 0.35→0.40 | — | −0.004 / −0.002 |
| neural weight uniform 0.50 / 0.75 (0.466) | — | −0.022 / **−0.047** |
| w_top 0.25→0.35 | — | −0.020 |
| RRF offset 3→5 / 3→1 / 3→10 | — | −0.006 / −0.002 / −0.020 |
| tail rescue 0→3 | — | −0.001 to −0.006 |
| V8 learned isomer reranker (RR/BOTH) | — | −0.021 / −0.020 |
| own FPNet / fe_A / fe_D retrains (7 arms) | — | −0.007 to −0.024 |
| canqiang PubChem join | — | −0.035 |
| canqiang ALPHA 0.6→0.85 / 0.4 | — | −0.008 / −0.009 |
| engine-1 gen_n_analog 6→12 | — | −0.009 |
| bgunshui second-scorer weight 0.5→0.3/0.4/0.6 | — | −0.006 each |

busyaprime runs (heliosli cell 19):

| run | change | LB |
|---|---|---|
| e3 | long-trained neural model | 0.453 vs 0.472 |
| e6 | NX isomer reranker | 0.414 |
| m1 | fragment check on V2 order | 0.477 |
| m5, m7 | leader-rule margins | 0.473 |

Other reported results:
- Running the same code twice can differ by ~0.002 because time guards skip stages (0.488 cell 0).
- flexonafft v3-v13 (anchored cell 28):
  - isomer ranker at rank 2: 0.368
  - extra libraries to rank 1: 0.478 (−0.014)
  - FPNet fold ensemble in main engine: 0.477
  - FPNet TTA: 0.483
  - inert changes: 0.492

## 6. Compliance flags

- **GNPS-NIST14-MATCHES: 117 rows** in taeyangg4's extlib (BUILD.json). These are GNPS spectra with NIST14-derived annotations, not NIST spectra. They are used in 0.495 and flexonafft. Low impact but NIST-derived; drop them if we reuse the library.
- The PubChem depositor flag includes the "NIST Mass Spectrometry Data Center" (frozen md cell 11). This is PubChem metadata, not spectra. Low risk.
- **ICEBERG/GLACIER weights** (ms-pred, packaged by Ahmed Berat Özer): the training set is not stated in these notebooks. The original ms-pred papers trained on NIST20. Verify whether the packaged checkpoints are NPLIB1/MassSpecGym models before any reuse. The same check applies to heliosli's ICE-T fullT.
- No exploitation of the visible test.parquet. It is only hashed to detect the rerun (0.495 cell 4) and read at rerun for precursor/adduct (mass prior, network). Test-set transduction (N-1c) uses spectra only, no labels.
- heliosli: public-LB probing with methane decoys is legal but overfits the 30% public split. Its "0.496" is not reproducible from the public demo weights.
- `is_casmi_subset` MassBank rows are excluded, which is good.

## 7. Reusable ideas and what distinguishes each notebook

**Reuse:**
1. **Protect rank 1.** Every neural or learned signal gains only on ranks 2-25. Moving rank 1 cost up to −0.047. Our rank-1 changes need a strong, separately validated judge.
2. **Class-1 shortcut.** An extlib overlay that inserts a reference-match structure at rank 1 (cos ≥ 0.80, ≥ 4 peaks) was the largest single knob. Build our own provenance-clean GNPS/MassBank/MoNA/MSnLib library with the NIST14-matches rows removed.
3. **Test-set molecular network with train anchors** (D-L1): +0.005 total, cheap, CPU-only.
4. **timsTOF mass-error prior** (center −1.5 ppm) as a ranks-2-25 penalty.
5. **Documentation prior** (`pop`, spectral-library and NP flags). This is the biggest reason the PubChem channel works (panel MRR 0.512 → 0.951 with pop). It helps classes 1 and 2 but hurts class 3 by design.
6. **Ensemble a retrained scorer, don't replace it.** Swapping one in alone gave 0.460; the z-score ensemble gave +0.001.
7. **For class 3:** analog generation (P5, +0.002) and formula-conditioned de novo (FRIGID). These are the only routes beyond database lookup, and heliosli is the one public attempt.
8. **heliosli's training-structure bias:** learned rerankers score train structures ~0.34 SD lower. Freeze train-set candidates in place, or correct for it.

**Distinguishers:**
- **0.495:** the ablation record and taeyangg4's FR/P5/D-L1 stack.
- **0.488:** the same history with a smaller stack, and evidence that offline metrics mislead.
- **flexonafft:** a one-constant fork (TAU 0.75), probably flat given the 60-arm data. Its v1-v13 log is useful negative evidence.
- **heliosli:** the only one that is architecturally different (de novo generation, contrastive retrieval, joint LTR, LB-probe calibration). It is not reproducible from the public weights.

## Top 5 findings

1. All four notebooks (and ~90% of public notebooks ≥ 0.46) share one frozen 0.465 pipeline. Gains since then come from post-hoc overlays worth +0.001 to +0.006 each, which is LB-noise scale (one molecule ≈ 0.004).
2. Rank 1 is sacred. Most of the MRR comes from leaders, and letting learned models move leaders lost 0.02-0.06. heliosli's probe suggests rank-1 accuracy is about 0.46.
3. The largest single knob was the external spectral-library rank-1 overlay (TAU 0.80, +0.006). It is a class-1 lever (~17-21% of the test), so our own clean library is a priority. The current public one is 98% GNPS multiplex-synthesis spectra and has 117 NIST14-matched rows.
4. No leak-free CV drives decisions. Constants are tuned on the public LB, offline panels mispredicted the board repeatedly, and private-LB robustness is unknown.
5. Class 3 is barely addressed. Only analog generation (P5) and heliosli's FRIGID de novo, which ships with demo weights, go beyond database retrieval. That is our clearest opening.
