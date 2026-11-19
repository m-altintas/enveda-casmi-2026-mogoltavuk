# Literature review: MS/MS structure identification for CASMI 2026

Date: 2026-11-19. Citations and URLs are in `docs/references.md`. Items marked **[UNVERIFIED]** could
not be confirmed from a primary source. Throughput figures for the T4 are my own extrapolations from
the paper hardware (roughly 3x slower than an A5000 or RTX 6000 Ada) and need measuring.

## Setting recap

The task is MRR@25 on InChIKey block 1. About 400 molecules, with 1-16 Bruker timsTOF spectra each,
10 adducts. Classes 2 and 3 are about 80% of the test set. The notebook runs offline in 9 h on a T4 or
P100. NIST data and NIST-derived weights are banned. Two consequences follow:

- Class 2 is a **candidate retrieval and ranking** problem. Its ceiling is set by recall: whether the
  true structure is in our offline pool for the right formula or adduct. Its MRR is set by how well
  the ranker separates isomers.
- Class 3 is **de novo**. In the literature even the best methods with an *oracle formula* reach
  about 9% top-1 and 12% top-10 on MassSpecGym. Class 3 can add a small tail of MRR, but it cannot
  carry the score.

## 1. Spectrum to fingerprint to database (CSI:FingerID, MIST, ESP)

- **CSI:FingerID / SIRIUS** (PNAS 2015, Nat Methods 2019). Fragmentation tree, then kernel
  fingerprint, then PubChem search. It won CASMI 2016 Category 2 (as CSI:IOKR) and CASMI 2017
  Categories 1, 2 and 4 (33% top-1). **It cannot be used here.** Since SIRIUS 5, CSI:FingerID and
  CANOPUS run only as a web service that needs an account, and the training set probably includes
  licensed NIST spectra **[UNVERIFIED]**. The fragmentation-tree formula step of SIRIUS runs locally.
- **MIST** (NMI 2023). Peaks are annotated with subformulae and a set transformer predicts a
  fingerprint. On MassSpecGym (MSG) it reaches hit@1 14.6 with mass-based candidates and 9.6 with
  formula-based ones. It is MIT-licensed. Public checkpoints exist for MSG and canopus (via the DiffMS
  and FRIGID releases), and none use NIST. It is cheap: one forward pass per spectrum, then a
  fingerprint cosine over any number of candidates. It is **Kaggle-feasible**.
- **ESP** (Bioinformatics 2024). An MLP+GNN ensemble. The published model was trained on NIST20,
  so its **weights are banned**. The architecture could be retrained on our data.
- **Objective mismatch** (NeurIPS 2026). Fingerprint BCE is misaligned with retrieval. Contrastive
  or ranking losses give better hit@1. The lesson: train fingerprint heads with a listwise loss over
  same-formula decoys.

**Verdict.** Fingerprint retrieval is a fast first-stage scorer that works on any candidate count.
On isomer-heavy pools it is clearly weaker than forward models (see below).

## 2. Forward prediction (structure to spectrum) for ranking

This is the clearest finding of the review. **On MassSpecGym, ranking candidates by forward-model
spectral similarity beats fingerprint retrieval by about 4x at hit@1**:

| Method (MSG, mass candidates, at most 256) | hit@1 | hit@5 | hit@20 |
|---|---|---|---|
| MIST (fingerprint) | 14.6 | 34.9 | 59.2 |
| JESTR (contrastive) | 15.1 | — | — |
| FraGNNet (forward) | 46.6 | 72.6 | 83.6 |
| ICEBERG 2.0 (forward) | 64.0 | 83.8 | 92.6 |
| GLACIER (forward) | 70.0 | 86.5 | 93.5 |

On the harder formula challenge (isomers only), GLACIER gets 49.9 hit@1 and MARASON 34.0. That
setting is the one closest to our class 2.

- **ICEBERG 2** (bioRxiv 2025, ms-pred). Autoregressive fragment generation plus intensity scoring.
  It is collision-energy and polarity aware. **MSG-trained weights (`msg_all`, `msg_simulation`) are
  public under MIT. The NIST weights are on request only, and we must not use them.** It runs at
  about 10.8 ms per spectrum on an A5000, which I estimate as roughly 15 spectra/s on a T4. A 3 h budget
  then covers about 150k predictions, or about 100 candidates per spectrum. It is feasible as a
  **re-ranker of a short list**.
- **GLACIER** (NeurIPS 2026, ms-pred). A single-stage fragment detector, 8x faster than ICEBERG (about
  370 spectra/s/GPU on an A5000, which I estimate as about 100/s on a T4). The MSG checkpoint is public.
  It is feasible for **several hundred to about 1,000 candidates per spectrum**. Caveat: the public
  CASMI notebooks note that GLACIER handles [M+H]+ only, so other adducts need ICEBERG or fine-tuning.
- **MARASON** (ICML 2025). Retrieval-augmented ICEBERG that matches fragments against reference
  spectra of similar molecules. That fits class 2 well: the candidate is new to the library but has
  library neighbours. I found no public weights.
- **FraGNNet, MassFormer, GrAFF-MS, SCARF.** All are behind ICEBERG and GLACIER on MSG, and their
  published weights are mostly NIST-trained. They only matter as retraining templates. GrAFF-MS is
  the fastest design.
- **CFM-ID 4.** Slow (seconds per molecule) and weak on MSG: 2% rank@1 in the JESTR comparison. Its
  training data provenance is **[UNVERIFIED]**. Not worth it here.

**Caveats for us.** (1) MSG candidate pools are capped at 256. A PubChem same-formula pool for a
400 Da natural product can hold thousands of entries, so a cheap first stage must prune them. (2)
MSG is mostly Orbitrap and QTOF data with [M+H]+ and [M+Na]+, while the test set is timsTOF with 10
adducts and several collision energies. Fine-tuning ICEBERG or GLACIER on the competition's own
training spectra, especially the Enveda and timsTOF portion, is probably required to keep the gain.
(3) The public notebooks in `ref/notebooks` already fuse ICEBERG and GLACIER z-scores within
same-formula groups. One of them reports that ICEBERG fusion *cost* 0.009 in one configuration, so
naive fusion is not automatically positive.

## 3. Contrastive / joint-embedding retrieval

- **JESTR** (Bioinformatics 2025). Contrastive spectrum and molecule encoders, regularised with
  same-formula PubChem decoys. MSG hit@1 is 15.1 (mass) and 11.9 (formula), only slightly above MIST.
  It is MIT-licensed with MSG checkpoints. Cheap at inference.
- **FLARE** (bioRxiv 2026). Peak-to-atom fine-grained alignment. MSG rank@1 43.2 (mass) and 22.7
  (formula). That is the best embedding-only number I could verify. No code found.
- **GLMR** (AAAI 2026). Contrastive pre-retrieval, then generative re-ranking. It reportedly reaches
  about 64-68% Recall@1 on MSG **[UNVERIFIED: seen only in search summaries; no code]**.
- **SpecBridge** (2026). DreaMS mapped into a frozen ChemBERTa space. **The v3 was withdrawn** after
  an evaluation-pipeline bug was found, so its numbers are not usable.
- **Cross-instrument CDG** (2026). Reports 42% top-1 in scaffold-disjoint 256-way retrieval and
  targets instrument shift, which is relevant to timsTOF. No code.

**Verdict.** Embedding retrieval is cheap and scales to full pools, so it belongs in the candidate
pruning stage. Training a dual encoder on our 2.5M spectra with a DreaMS initialisation and
hard-negative isomers is straightforward. Public CASMI notebooks already ship variants of this.

## 4. Self-supervised spectrum models

- **DreaMS** (Nat Biotech 2025). A transformer pretrained on GeMS, unlabelled GNPS/MassIVE spectra,
  with masked-peak and retention-order objectives. It gives 1024-d embeddings and is MIT-licensed
  with Zenodo and HF weights. The SSL weights are NIST-free. The data behind the fine-tuned heads is
  **[UNVERIFIED]**. It is the natural initialisation for any spectrum encoder (fingerprint,
  contrastive, de novo conditioning) and is cheap to run.
- **MS2DeepScore 2**. Predicts structural similarity between spectra. It is useful for class-1
  analogue search and for the neighbour-network propagation that public notebooks already use.
- **PRISM** (Enveda). SSL on more than 1B spectra. It is a blog post only, with no weights.

## 5. De novo generation: how far it gets

De novo results on MassSpecGym, all with an **oracle formula**:

| Method | MSG top-1 | MSG top-10 | NPLIB1 top-1 | NPLIB1 top-10 |
|---|---|---|---|---|
| SMILES/SELFIES Transformer, Spec2Mol, MIST+MSNovelist | 0 | 0 | 0-5.4 | 0-11.0 |
| MADGEN | 1.31 | 1.54 | 2.10 | 2.39 |
| MS-BART | 1.26 | 1.28 | 7.45 | 10.99 |
| DiffMS | 2.30 | 4.25 | 8.34 | 15.44 |
| Test-time tuned LM | 3.16 | — | 12.88 | — |
| FOAM (DiffMS+PubChem) **[UNVERIFIED]** | 1.50 | 10.28 | — | — |
| FRIGID | 9.05 | 12.23 | 14.16 | 25.27 |

- With a *predicted* formula (MIST-CF top-5), DiffMS falls from 2.30 to 1.86 on MSG. Formula errors
  cost a little, but not most of the score.
- The FRIGID abstract claims ">18% top-1 on MSG" while its Table 1 shows 9.05%
  **[UNVERIFIED discrepancy]**. FRIGID-base takes 6.6 s per spectrum on an RTX 6000 Ada, which I
  estimate at about 20-30 s on a T4. For about 300 class-3 candidates that is about 2-2.5 h, so it is
  feasible. The ICEBERG-guided refinement takes 41 s per spectrum, roughly 2+ min on a T4, so it is
  only affordable for a subset. Licence is Apache-2.0, with MSG checkpoints and ICEBERG MSG weights.
  NIST-free per the paper.
- DiffMS is MIT-licensed with Zenodo checkpoints, but slow: 131 s per spectrum on GPU. Not feasible
  at scale.
- MSFlow ("up to 45%") was **withdrawn for data leakage**. MSNovelist depends on CSI:FingerID.
- NPLIB1 (natural-product-rich, closer to our data) runs about 2x easier than MSG. If our class 3
  behaves between the two, expect top-10 of roughly 10-20% *with the correct formula*. That works out
  to an MRR contribution of about 0.03-0.06 on class-3 molecules. This is my estimate, not a
  published result.

**A practical hybrid.** Use de novo output as *candidate generation*, not as the final answer:
generate about 100-500 structures per spectrum, pool them with database candidates, and re-rank
everything with the forward model and embedding scores. That is how FRIGID itself gets its gains.

## 6. Formula annotation

- **MIST-CF** (JCIM 2024). Energy-based formula and adduct ranking without fragmentation trees. It
  came close to the CASMI 2022 winner without manual curation. MIT-licensed and fast.
- **BUDDY / msbuddy** (Nat Methods 2023). Bottom-up MS/MS candidate shrinkage, ML ranking and FDR
  estimates. Pip-installable and CPU-only.
- **SIRIUS** fragmentation trees (local Java). Strong, but needs a JRE in the notebook.

With 10 adducts and no MS1 isotope pattern guaranteed, **formula and adduct errors are the first
recall killer**. CASMI 2017's main failure mode was wrong formulas without isotope data. With
multiple spectra per molecule, a consensus across CEs and adducts helps here.

## 7. Lessons from past CASMI challenges

- **2016.** Machine-learning (CSI:IOKR) and chemistry-rule (MS-FINDER) methods were complementary.
  Using metadata and priors raised top-1 from about 30% (in silico only) to about 70% (full
  information). Priors such as reference counts and database membership matter a lot.
- **2017.** CSI:FingerID won the natural-product category. The main loss was wrong formulas.
- **2022.** Built from raw LC-MS/MS data and scored separately on adduct, formula, class and 2D
  structure. No consolidated results paper found **[UNVERIFIED: results page unreachable]**.

The general pattern: the winner is always the one with the **best candidate pool, the best formula,
and the best fusion of an orthogonal scorer with priors**, not the best single model.

## Bolder structural options (optional)

- **Make the forward model the primary ranker, not a post-ranker.** Today's public pipelines put
  ICEBERG and GLACIER after a fingerprint/LightGBM ranker. The MSG evidence (64-70 vs 15 hit@1)
  argues for the reverse: prune cheaply to the top 200-1,000 per formula, then let a fine-tuned
  GLACIER score dominate inside each formula group. The fingerprint/LightGBM score would act as a
  tie-breaker and prior.
- **Fine-tune GLACIER and ICEBERG on all non-NIST training spectra**, including the Enveda-180 and
  timsTOF subsets, with adduct tokens for all 10 adducts. This is where the instrument and adduct
  gap closes, and probably where most of the unclaimed class-2 MRR sits.
- **Generate-then-rank for class 3.** Run FRIGID-base samples plus a COCONUT-scaffold enumeration,
  pool them with the database candidates, and push everything through the same forward-model
  ranker.

## Ranked: top 5 approaches likely to add MRR on classes 2-3

1. **Fine-tuned forward-model re-ranking (GLACIER first, ICEBERG for non-[M+H]+) inside formula
   groups.** Evidence: about 4x hit@1 over fingerprint retrieval on MSG and about 50 hit@1 on
   formula-only candidates. Compliant: public MSG weights, MIT. Feasibility: GLACIER can take about
   1k candidates per spectrum, ICEBERG about 100. *Effort: medium-high* (packaging ms-pred offline
   plus fine-tuning on 10 adducts and timsTOF, about 1-2 weeks). **Expected gain: largest on
   class 2.**
2. **Recall-first candidate pool plus formula/adduct consensus.** An offline PubChem subset indexed
   by formula, plus COCONUT, ranked by MIST-CF or msbuddy. Formula votes are pooled across a
   molecule's spectra and adducts. This raises the ceiling for every downstream scorer. *Effort:
   medium* (data engineering and Kaggle dataset size limits, about 1 week).
3. **Listwise-trained dual encoder / fingerprint model on DreaMS initialisation with same-formula
   hard negatives** (JESTR/FLARE recipe plus the objective-mismatch lesson). It acts as the fast pruner
   and as a second, orthogonal score for a learned (LambdaMART) fusion with forward-model scores and
   priors. *Effort: medium* (about 1 week, GPU training offline).
4. **Generate-then-rank de novo for class 3 (FRIGID-base, Apache-2.0, MSG weights)**, conditioned on
   the consensus formula and re-ranked by item 1. Its outputs fill ranks only where database
   candidates score poorly (confidence routing). Expected top-10 is about 10-20% *given the right
   formula*. *Effort: high* (environment, about 2-3 h of T4 time, routing logic; about 1.5-2 weeks).
   Small but non-zero gain, and nothing else touches class 3.
5. **Neighbour and analogue propagation with retrieval-augmented scoring** (MS2DeepScore/DreaMS
   library neighbours to Tanimoto-weighted candidate boosts, MARASON-style use of reference spectra
   of near neighbours, plus natural-product priors such as COCONUT membership and PubChem reference
   counts). Public notebooks already show gains from the network and prior arms. *Effort: low*
   (days), with the risk that most of this gain is already in the public baselines.
