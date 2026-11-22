# New public notebooks since 2026-11-19 (read 2026-11-22)

Sources: `ref/notebooks/<slug>/` (.ipynb and .txt). Cell numbers are 0-based over all cells of the named notebook.
This note builds on `notebooks-A-top-lineage.md`, `-B-`, `-C-` and `synthesis.md` and does not repeat them.
Tags: **[V]** means I checked it in code or by diffing the notebooks. **[C]** means the authors claim it in markdown and I did not check it. **[I]** means it is my inference.
None of the notebooks saved outputs (all `outputs` lists are empty), so every number below comes from a markdown claim, not from a run log.

## 0. Headline

- The public frontier moved from 0.495 to 0.498. It did so through **one new signal, APRIOR**: an adduct-pattern prior on ranks 2-25 (goodpjw2008). It is worth about +0.003 and is the only new component with a measured LB gain. The rest are reruns, a uniqueness constraint that tied, and heliosli demo-weight layers.
- The ablation record grew from 60 to 66 one-knob arms. All 6 new arms sit on the 0.495 base and none beats it. The record also adds a clean "overlay OFF" arm: the external-library rank-1 overlay is worth **+0.007**.
- One new rule-of-thumb is confirmed again. APRIOR lets the prior move rank 1 (APRIOR-G) and scores 0.459: **−0.039** against the 0.498 run, or −0.036 against 0.495 as the authors put it, even though it was the best rule offline.
- The local-validation notebook publishes no results. Its design has leakage paths (section 4). A sibling panel (arsen123's) has already been shown not to track the board.
- The test-set facts are thin. The most useful one: **the visible `test.parquet` is mostly copies of training spectra** (369/400 molecules at cosine ≥ 0.995). Statistics computed on the visible file therefore do not necessarily describe the hidden test.

## 1. Per notebook

### 1.1 alexchilton, "0.498 What Moved the Board: 66 Arms"
- **What it is [V]:** goodpjw2008's 0.498 notebook run verbatim. Every one of its 22 code cells is byte-identical to `enveda-casmi-stack-aprior-uniq-lb-0-498` (I MD5-matched each cell). The only new content is markdown: cell 1 ("Where we are"), cell 38 (goodpjw's measurements, copied) and cell 40 (submission table).
- **New versus the 60-arm version [V]:** 14 new submission refs (diff of the ref columns in cell 40 against the old cell 31):
  - 6 one-knob arms on the 0.495 base: `_NNET_LOCK1` False, `_NNET_ARM` C and A, arsen123 entropy challenger, pablodiegoo edge weight + mass rule, adityaraj0612 train retrieval.
  - 8 goodpjw/UNIQ/APRIOR submissions.
  - The "ideas tested and dropped" list C1-C6.
- **LB claim [C]:** 0.498 (sub 58677356), the same as goodpjw2008's 58655983. Board on 2026-11-15: silver 0.488, gold 0.503 (rank 20), leader 0.549.
- **Key statements (cell 40) [C]:**
  - Of 66 arms, 4 gained more than +0.002, 22 tied and 38 fell.
  - Max gain +0.006 (extlib TAU 0.85→0.80). Max loss −0.047 (neural weight 0.75 uniform).
  - Only 10 of the 45 climb steps are the authors' own changes.

### 1.2 goodpjw2008, "Stack + APRIOR + UNIQ | LB 0.498"
- **Base [C]:** taeyangg4's 0.495 (network D-L1 + FR 3-25 + P5) with its cells unchanged, except the overlay cell (cell 3 markdown). Three additions follow.
- **(a) Overlay checks, cell 29 (lines marked `# ours`) [V]:**
  - Structure identity is the InChIKey-14 metric key instead of the SMILES string.
  - Exact-mass check: the matched structure's mass is compared with the molecule's median neutral mass, computed over each spectrum's own adduct. Mismatches are rejected.
  - Tier-2 hedge: a match with cosine in [0.72, 0.80) goes to rank 2 and rank 1 is kept (idea credited to zz3t3rn41).
- **(b) APRIOR, cell 41 [V]:**
  - Training data: one LightGBM classifier per adduct ∈ {[M+H]+, [M-H]-, [M+CH2O2-H]-, [M+Na]+}, trained on 60k sampled enveda-180 molecules from `train.parquet`, 300 trees, num_leaves 63.
  - Label: whether the molecule was recorded with that adduct.
  - Features: Morgan-2 count FP (1024), 22 acid/base SMARTS counts, 11 RDKit descriptors.
  - Scoring: the observed pattern `y` comes from the test file's adduct set for each molecule, and `ll = Σ y·ln p + (1−y)·ln(1−p)` with p clipped to [1e-3, 1−1e-3]. The list is re-sorted by `−1.5·ln(rank) + 0.5·ll`.
  - Rank 1 is kept (`_AP_KEEP1=True`). Candidates without features get the list median. Molecules with no adduct in the 7-adduct set are skipped.
  - The model is trained inside the scoring rerun, under a 1500 s cap.
- **(c) UNIQ 1.1, cell 43 [V]:**
  - Rule: when one structure is rank 1 for several test molecules, the owner is the molecule whose spectra best match that structure's train reference spectra (same adduct; greedy cosine with 0.01 Da bins and sqrt intensity; ≥ 4 peaks; owner needs e ≥ 0.60 and a lead ≥ 0.05). The other claimants move it to rank 2.
  - Fallback: without references, the fold-safe FPNet z-gap decides (δ = 0).
  - SINK: the structure moves to the end of other lists when the owner's e ≥ 0.85.
- **LB claim and evidence [C]:** 0.498 (58655983). Per cell 44, UNIQ + checks alone gave 0.495 (+0.000), so APRIOR ≈ **+0.003**, from one run. Run-to-run noise is about ±0.002.
- **APRIOR diagnostics [C], cell 44:**
  - Held-out AUC: [M-H]- 0.946, formate 0.903, [M+H]+ 0.824, [M+Na]+ 0.751.
  - Calibration: honest on held-out enveda-180, over-confident on the 250 NP examples (a gap of 4 is right ~80% of the time, not 98%). That is the reason for λ = 0.5.
- **Caveat [I]:** APRIOR can still reach rank 1 indirectly. UNIQ runs after it, and when UNIQ demotes a duplicate leader, the APRIOR-sorted rank 2 is promoted (cell 3 says so).

### 1.3 heliosli, "0.498 public demo" versus "0.496 public demo"
- **Code diff [V]:** the notebooks have 31 cells against 30, and only three cells differ:
  - **Cell 26:** CV-JOINT is re-enabled. `CVJ_SWAP, CVJ_INS = 2.66, 0.58` (it was `1e9, 1e9`, i.e. off). The 0.496 comment had recorded a "ruler v3 layer estimate −0.0131 on the hidden blocks" for this layer.
  - **New cell 29, C3:** after the FRIGID merge, the single best *outsider* by the frozen pipeline's own neural score (sanpier model, `outsider_neural_features.parquet`) is inserted at rank 2 when its score exceeds the rank-2 score by more than θ = 1.5. Rank 1 never moves, and lists already changed by M5 are skipped.
  - **Cell 30:** the old M5-B cell, shifted.
- **Markdown [V]:** not updated. Cell 0 still reads "LB 0.477 · Two 0.472 Fixes", so the 0.498 claim exists only in the kernel title.
- **Interpretation [I]:** CV-JOINT on + C3 ≈ +0.002 over 0.496, inside noise. CV-JOINT and M5 use heliosli's datasets, whose READMEs say they hold demo weights (see A §0), so the score cannot be reproduced. C3 itself needs only public weights.

### 1.4 kozykappa, "local validation set"
Covered in section 4. **LB claim:** none. **Outputs:** none.

### 1.5 huichieh, "LB 0.487 Expanded Candidate Pool"
- **What is new [V]:** one cell (26). After the full 0.487 pipeline (guhongbin v589 lineage, with Takumu Hata's extlib), the final 25 are pooled with up to 20 outsiders the pipeline has already scored (`baseline_rank > 25` in `neural_candidate_features`/`outsider_neural_features`). The pool is re-ranked by `1/(3+b) + 0.75/(3+n)` with rank 1 kept, then cut to 25.
- **No new candidate source is added [V].** The "expanded pool" re-admits candidates the pipeline already generated and dropped.
- **Inherited text [V]:** cells 1-4 are copies of other authors' write-ups (alexchilton's arm table, bgunshui's Chinese 0.480 table, a "0.485+ SOTA" banner).
- **LB claim [C/I]:** the title says 0.487, which equals the base. No separate arm score is given, so the expansion is probably ±0 [I].
- **Related evidence:** outsiders 20→40 + 3-slot rescue was −0.008 (bgunshui table, cell 3), and tail rescue 0→3 was −0.001 to −0.006 (alexchilton).

### 1.6 coltondowning, "Neutral losses don't rank candidates"
- **Method [V]:**
  - Six loss rules (sugar 162/132/146/176, carboxyl, amine, methoxy, acetyl, water), each mapped to a SMARTS.
  - Candidates: their own NP library, 190-470 Da, ±0.01 Da window.
  - Ranking: by mass only, then by hand-weighted reward/penalty variants. Molecules: 2,500 train molecules (first ~400k train rows).
- **Claims [C]:**
  - Decoy losses fire on ~0.4% of spectra and real losses on 6-27%.
  - P(group | loss) is low: sugar 1.8% (base 1.1%), carboxyl ~41% (the best).
  - Every reward variant loses to mass-only, and the loss is worst on the sugar subset.
  - The "no evidence" subset is identical across variants (the control).
- **Assessment [I]:**
  - The result is valid for hand rewards. The P > 0.5 argument does not apply to a learned feature (an LTR uses likelihood ratios, not hard promotions).
  - A sugar base rate of 1.1% in train looks low for an NP-rich set, so the SMARTS may be too strict.
  - This is no evidence against loss-consistency features inside our LambdaRank, but it does put a low ceiling on them.

### 1.7 evgendvorkin, "Deep EDA & Molecular Clues"
- **Content:** 46 descriptive experiments on `train.parquet` only (no test-set analysis). Part II is a verbatim reproduction of taeyangg4's 0.495 (cells 129-165; "our rerun pending").
- **Facts [C]:**
  - train has 2,539,608 spectra.
  - 25,298 of 51,291 formulas have more than one IK14.
  - Close-CE versus far-CE pairs: new-peak intensity share 2.5% against 43.0% (221 structures).
  - Two-candidate isomer duels: cosine picks the wrong isomer in 18/274, and those errors cluster in 11 formulas.
  - sqrt intensity beats raw, top-20 and IDF weighting. IDF gives no net gain.
  - Dimer adducts ([2M+Na]+) produce high cross-structure cosine.
  - Random row splits leave familiar structures in train for most validation spectra.
- **Own LB arms (cell 2) [C]:** see the table in section 2. The best is 0.492 (N-1c λ 0.35).

### 1.8 flexonafft, "Anchored Spectral Network"
- **Not new [V].** The file timestamps are 2026-11-19, the content is the v18 already covered in A (§0, §5), and the one change is TAU 0.80→0.75. Its v14-v18 rows are still "pending".
- **Where the answer is:** alexchilton's arm 58151856 measured the same knob on the ozertuu line: 0.484→0.484 (±0).

## 2. Every LB arm reported (one-knob unless noted)

Delta = arm − its base. One molecule moving from rank 2 to rank 1 ≈ 0.004, and reruns vary by ±0.002. Sources:
- AC = alexchilton 66-arm, cell 40 (and cell 38 for the goodpjw rows)
- GP = goodpjw2008, cell 44
- ED = evgendvorkin, cell 2
- HC = huichieh, cells 1 and 3
- FX = flexonafft, cell 28
- HL = heliosli, inferred from the code diff

**New since 2026-11-19**

| base | component / knob | Δ | source |
|---|---|---:|---|
| 0.495 taeyangg4 | `_NNET_LOCK1` True→False (network may change rank 1) | −0.004 | AC |
| 0.495 | network arm D→C | −0.001 | AC |
| 0.495 | network arm D→A | −0.001 | AC |
| 0.495 | arsen123 spectral-entropy rank-1 challenger after overlay | 0.000 | AC |
| 0.495 | pablodiegoo neighbour-confidence edge weight + mass rule | −0.001 | AC |
| 0.495 | adityaraj0612 train-spectrum retrieval after overlay | 0.000 | AC |
| 0.495 | UNIQ 1.0 (library rule only) | 0.000 | GP/AC |
| 0.495 | UNIQ 1.1, FPNet fallback margin 0.10 / 0.0 | 0.000 / 0.000 | GP/AC |
| 0.495 | UNIQ 1.1 + overlay checks (IK14 identity, exact mass, tier-2 rank-2 at cos 0.72-0.80), both margins | 0.000 | GP/AC |
| 0.495 (UNIQ+checks) | **external-library rank-1 overlay OFF** | **−0.007** | GP/AC |
| 0.495 (UNIQ+checks) | **+ APRIOR, ranks 2-25** | **+0.003** | GP/AC |
| 0.498 | APRIOR-G: prior may change rank 1 | **−0.039** (0.459) | GP/AC |
| 0.496 heliosli | CV-JOINT on (2.66/0.58) + C3 outsider→rank 2 (two changes) | +0.002 | HL [I] |
| 0.487 v589 | expanded pool: + up to 20 scored outsiders, re-RRF, rank 1 kept | ≈0 (title = base) | huichieh [I] |
| 0.487 (ED) | MASS + RR8 isomer reranker α 1.0 / α 0.5 | −0.021 / 0 | ED |
| 0.487 | MASS lead 4 ppm | 0 | ED |
| 0.487 | neural top weight 0.35 | −0.005 | ED |
| 0.487 | N-1c network reproduction | +0.001 | ED |
| 0.488 | "graph-consistent fragmentation" (aggressive structural promotion) | −0.018 | ED |
| 0.488 | network / CE / adduct tests (V33-36, unspecified) | 0 | ED |
| 0.488 | N-1c λ 0.35 / 0.40 / 0.45 | +0.004 / +0.002 / −0.002 | ED |
| 0.479 bgunshui | ensemble own + public neural (z-mean) | +0.001 | HC (cell 3) |
| 0.479 | own neural model replaces public | −0.019 | HC |
| 0.479 | physical check + provenance reranker stacked | −0.007 | HC |
| 0.479 | PubChem gate removed (aggressive insert) | −0.013 | HC |
| 0.479 | outsiders 20→40 + 3-slot rescue | −0.008 | HC |
| 0.478 (page) heliosli "happy to make public" | verbatim rerun on another account | 0.468 (−0.010 vs page) | HC |
| 0.478/0.481/0.482 pages (Kunal Desale, zz3t3rn41, ozertuu) | verbatim reruns | −0.002 / −0.004..−0.007 / −0.004 | HC |
| 0.481 (page) romanrozen v9 | V8 = BOTH + bgunshui scorer v2 | −0.020 | HC |

**Already in the 2026-11-19 notes (AC, carried; full list for completeness)**

| base | knob | Δ |
|---|---|---:|
| ozertuu 0.478 | extlib TAU 0.85→0.80 / →0.90 | **+0.006** / 0 |
| ozertuu 0.478 | POP_W, SPEC_W 0.12→0.10 | 0 |
| ozertuu+TAU0.80 0.484 | TAU 0.80→0.75; K_PEAKS 4→3; LIB_TAU 0.90→0.95 | 0; 0; 0 |
| N-1c 0.488 | LAM 0.25→0.50 / →0.35 / (0.35→0.40) | −0.004 / +0.004 / −0.002 |
| N-1c 0.488 | edge TAU 0.6→0.5 | 0 |
| Gold Apex 0.481 | V8 MASS→BASE / →RR / →BOTH | 0 / −0.021 / −0.020 |
| zz3v2 0.487 | NP_PROMO_MARGIN 0.048→0.030; LIB_HIT_GATE 0.75→0.78 | 0; 0 |
| guhongbin v461 0.454 | engine-2 depth 6→7; gen_n_analog 6→12 | −0.006; −0.009 |
| guhongbin v465 0.456 | depth 6→7; own fpnet_full1; own fe_A ×4; own fe_D | −0.006; −0.013; −0.017..−0.024; −0.024 |
| bgunshui 0.480 | w_ours 0.5→0.4 / 0.3 / 0.6 | −0.006 each |
| sanpier 0.466 | w050o3 / w075o3 / w025o1 / w025o10 | −0.022 / −0.047 / +0.001 / −0.020 |
| romanrozen 0.468 | V3 rescue; V4 w_mid 1.0; w 0.25/0.75; offset 3→1 | 0; +0.002; +0.004; −0.002 |
| romanrozen 0.472 | w_top 0.35 / 0.15; tail rescue 3; offset 5 | −0.020 / 0; −0.001; −0.006 |
| busyaprime 0.477 | w_top 0.15; w_mid 0.875; rescue 3 | 0; −0.004; −0.006 |
| Spectral Parallax 0.472 | w_mid →0.75 | 0 |
| nursrijan 0.435 | FRAG_LAM 0.5; licence-filtered MassBank promotion; Tanimoto tail union; EXT_BONUS 0.05 | 0; −0.001; −0.003; 0 |
| canqiang E006 0.440 | ALPHA 0.85 / 0.4; PubChem join; shortlist 40→80; library shield | −0.008 / −0.009; −0.035; 0; 0 |
| v7c 0.441 | MetFrag-lite gap 0.5→0.8; ICEBERG-only fragment; group fragment fallback | 0; −0.001; 0 |
| antriksharya 0.443 | rank2→rank2e1 | −0.001 |
| rel150 0.446 / V22 0.451 / flexonafft 0.462 | engine-2 depth 6→7 | +0.004 / 0 / −0.006 |
| V22 0.451 | own FPNet A | −0.007 |
| 0.467 | GL_LAM 1.0→1.5 (5 identical rows, scores 0.467..0.447) | unclear |
| FX 0.492 | v2 library-confirmed neighbour vote; v7 old leader at rank 2 on overlay; v8 rank-2 vote; v9/v10 fold FPNet in PubChem channel | 0 each |
| FX 0.492 | v3 isomer ranker pick at rank 2 | −0.124 |
| FX 0.492 | v5/v6 extra libraries (extlib2, GNPS community, Enveda-180) to rank 1 | −0.014 |
| FX 0.492 | v11/v12 fold-FPNet mean in main engine | −0.015 |
| FX 0.492 | v13 FPNet TTA (8 views) | −0.009 |
| taeyangg4 ladder | GNPS extlib rebuild 0; FR 3-25 +0.001; P5 +0.002; network λ0.35 +0.004; D-L1 +0.001; "plus" library 0; Enveda-180 overlay 0 | — |

**Offline-only results (AC cell 40, C1-C6) [C]:**
- **C1:** delta-transform injection reaches 1/250 holdout molecules.
- **C2:** arsen123's held-out panel prefers TAU 0.85 over 0.80 by 0.018 [0.010, 0.028], while the board prefers 0.80 by 0.006. The panel is anti-correlated with the board on this knob.
- **C4:** every cross-channel top-2 swap lowers the holdout MRR (−0.018 to −0.030).

## 3. Facts about the test set and data

| fact | how it was established | tag |
|---|---|---|
| The visible `test.parquet` overlaps train: 369 of 400 visible molecules have a train spectrum at cosine ≥ 0.995. In commit runs every leader therefore has library match 1.0 | AC cell 40, C6; huichieh cell 27 ("visible molecules are copies of training spectra") | [C], two independent authors |
| Visible test: 3.0 spectra per molecule against 6.3 in enveda-180. [M+H]+-only molecules are 64.5% of the test against 55.4% of train. Spectra per molecule range 1-16, median 3 | GP cell 44 (from the visible file); kozykappa cell 1 comment | [C]. Describes the **visible** file. Whether the hidden test was sampled the same way is unknown [I] |
| enveda-180: 182,941 molecules, 1.15M timsTOF spectra. Adduct recording rates per molecule: [M+H]+ 0.93, [M-H]- 0.38, formate 0.06, [M+Na]+ 0.06 | GP cell 44 | [C]; the labels are computed in code [V] |
| Absent adducts are soft evidence: the test appears to keep roughly half of each molecule's spectra | GP cell 44 | [C/I] |
| The external-library overlay fires on enough public molecules to be worth +0.007 → a meaningful class-1 share has a public reference spectrum at cosine ≥ 0.80 | GP/AC arm 58641177 | [C]; consistent with our 17-21% class-1 estimate [I] |
| Duplicate leaders across test molecules occur (UNIQ was built for them), but correcting them moved nothing at three decimals | GP cells 43-44 | [C] |
| Public board ≈ 125 molecules (~31%). Board on 2026-11-15: leader 0.549, gold 0.503, silver 0.488 | AC cell 1, huichieh cell 29 | [C] |
| No notebook establishes the class mix, the NP share or mass-error offsets of the hidden test. The EDA is train-only, and the −1.5 ppm timsTOF centre comes from older notebooks | — | [V] (absence) |

## 4. The local-validation notebook (kozykappa)

**What it does [V]:**
- **Molecules:** about 400 held-out molecules built from external measured spectra: samartalwar MassBank (with `is_casmi_subset` rows dropped) and taeyangg4's GNPS-full extlib (cell 5).
- **Exclusions:** any structure whose metric key (stereo removed, RDKit tautomer canonicalised, IK14) matches a train structure or a tautomer of one, the 751 NP-table external reference structures, or the NP panel.
- **Filters:** neutral, CHNOPS+halogens, 157-1159 Da. Each spectrum keeps a single test adduct consistent with its precursor within 10 ppm + 2 mDa.
- **Mix:** 75% NP-table structures, ≤ 15% MULTIPLEX-SYNTHESIS, at most 6 spectra per molecule, intensities rescaled to the test convention.
- **Run:** writes a fake competition with the test schema and runs the frozen 0.465 pipeline plus both neural scorers and the consensus variants V1/V2/CUSTOM.
- **Outputs:** per-stage MRR, `val_candidates.parquet` (a training table for a planned "step 2" isomer reranker and confidence gate), and a comparison table against the stage LBs 0.465 / 0.466 / 0.468 / 0.477.

**Does it correlate with the LB? Unknown.** The notebook has no saved outputs and its markdown reports no numbers [V]. The only external evidence on this kind of panel is negative:
- arsen123's held-out panel ranked TAU 0.85 above 0.80 by 0.018, while the board preferred 0.80 by 0.006 (AC C2).
- APRIOR-G was +0.0024 on a held-out set and +0.0082 on NP examples, but −0.036 on the board (GP).

**Leakage and bias risks:**
1. **Overlay contamination [V]:** the validation spectra are taken from the same `taeyangg4/casmi26-extlib-gnps-full` that the 0.495 overlay searches. Any stage past CUSTOM (overlay, tier-2, UNIQ) would see a self-match at cosine 1.0. The notebook stops at CUSTOM, so the panel cannot rank the overlay, which is the largest knob.
2. **Forward models [C/I]:** ICEBERG/GLACIER were trained on MassSpecGym/public libraries that include MassBank/GNPS. The author acknowledges this (cell 0). GLACIER/ICEBERG reorder within formula in the top 40, so the panel overstates them.
3. **Documentation prior [I]:** a MassBank/GNPS structure is almost always one with public spectral-library depositors in PubChem. The PubChem channel adds a spectral-library-depositor bonus and pop, so the answer is systematically favoured over its isomers, more than in the hidden test.
4. **Novelty mix [V/I]:** every train structure is excluded, so the panel holds no class-1 molecules. Our probe puts class 1 at about 17-21% of the test. The 75% NP share is a guess, not a measurement.
5. **Domain [C]:** Orbitrap/Q-TOF spectra, not timsTOF. The adduct mix depends on what the libraries record, and precursor errors differ.
6. **Strength [V]:** candidate generation and the metric key are the real ones, and exclusion uses the metric's own identity, including tautomers. This is better than the in-sample panels used before.

**Verdict [I]:** it is useful as a *training table* for class-2 rerankers. It is untrustworthy as an LB ruler, especially for library/overlay or documentation-prior decisions. Our `specval` already uses CV molecules from the competition's own timsTOF data, which is the better design. If we borrow anything, borrow the exclusion-by-metric-key logic and the per-stage paired bootstrap.

## 5. Ideas worth adding, ranked

Expected value is for our pipeline (LB 0.317, which has no rank-1 protection layering), not for the 0.495 stack.

| # | idea | evidence | expected value for us | effort | compliance |
|---|---|---|---|---|---|
| 1 | **Adduct-pattern likelihood (APRIOR) as a LambdaRank feature** (`ll` and per-adduct p, plus `ll − max ll in list`) | +0.003 on 0.495 at ranks 2-25 only [C]; AUCs 0.82-0.95 [C]; code [V] | **+0.003..+0.010** [I]. Our ranker has no ionisation-chemistry signal, and as a feature it also informs rank 1, where the stacks could not use it safely. Risk: APRIOR-G's −0.036 shows that a hard rank-1 rule fails, so let the LTR learn the weight and check it in OOF CV | low (one LightGBM per adduct on enveda-180) | Clean: competition train only. Train **out-of-fold** relative to our CV molecules, or train structures leak their own labels. Build labels by subsampling train spectra about 50% to mimic the test's missing adducts |
| 2 | **External-library rank-1 match** (cos ≥ 0.80, ≥ 4 peaks, 10 ppm, IK14 identity, exact-mass check; tier-2 at 0.72-0.80 → rank 2), or the same signals as LTR features | overlay OFF = −0.007 on 0.495 [C]; TAU 0.85→0.80 +0.006 [C] | **+0.005..+0.015** [I]. Class 1 with public references is where we lose the most against 0.495 | medium: needs our own clean library | taeyangg4 extlib: drop the 117 GNPS-NIST14-MATCHES rows; 98% MULTIPLEX-SYNTHESIS; CC BY-NC-SA. Prefer a rebuild from GNPS/MassBank/MoNA/MSnLib with provenance |
| 3 | **Test-set network with train anchors (D-L1)** as features (neighbour-weighted Tanimoto support) | +0.004..+0.005 total [C]; new: letting it move rank 1 costs −0.004 [C] | +0.003..+0.006 [I]. Partly covered by our analog-support features | medium | Clean (spectra only, no labels) |
| 4 | **UNIQ: one structure per test molecule** (post-hoc, reference-cosine owner) | 0.000 on the board in 4 variants [C] | +0..+0.002 [I]. May matter more for us if the PubChem popularity prior puts the same popular structure first for several molecules. Measure the duplicate-leader rate first | low | Clean |
| 5 | **Train-label consistency features from neutral losses** (loss present × substructure present) | hand rewards lose everywhere [C]; P(group\|loss) ≤ 41% | ≈0..+0.002 [I] | low | Clean |
| 6 | **C3-style outsider insertion at rank 2** | +0.002 combined with CV-JOINT [I] | n/a. We rank the whole pool jointly | — | C3 uses public weights; CV-JOINT/M5 are heliosli **demo/private weights**, not reproducible |
| 7 | **Expanded pool via outsiders / tail rescue** | ≈0 [I]; rescue arms −0.001..−0.008 [C] | skip | — | — |
| 8 | **Kozykappa-style external validation panel** | no results; sibling panel anti-correlated with the board | skip as a ruler; at most a class-2 training table | — | MassBank per-record licences; GNPS-full has NIST14-matched rows |

**Bolder options (optional):**
- **APRIOR as a multi-task head.** Use APRIOR as an auxiliary target of our fingerprint/embedding MLP: predict P(adduct observed | structure), and train the spectrum side to predict which adducts a molecule was recorded with. The pattern is then a learned joint signal rather than a separate prior. It is worth trying only if feature #1 shows OOF gain.
- **A calibrated rank-1 gate.** Every public stack hard-codes "never move rank 1". Our single LTR moves rank 1 freely. A rank-1 gate calibrated on our OOF CV (keep the library/documentation leader unless the model margin exceeds a threshold) is the cheapest way to import the rule that cost the stacks 0.02-0.05 whenever they broke it.

## 6. Compliance summary

- **APRIOR, UNIQ, overlay checks, network:** competition data only [V].
- **taeyangg4 GNPS-full extlib (used by 0.498, kozykappa, dvorkin):** 117 GNPS-NIST14-MATCHES rows [C, BUILD.json per A §6]. These are NIST-derived annotations, so drop them.
- **heliosli 0.498:** CV-JOINT and M5 load `heliosli/*` datasets that contain demo weights [C, README per A]. Their provenance is undocumented and the score cannot be reproduced. Do not reuse.
- **ICEBERG/GLACIER inside every 0.465-derived stack:** checkpoint provenance is still unverified (A §6).
- **kozykappa** attaches popwenman's v80 scorer kernel output and the sanpier scorer, both trained on competition data. Its validation spectra fall under MassBank per-record licences (CC BY / CC BY-NC-SA).
