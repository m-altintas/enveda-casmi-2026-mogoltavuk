# Class 3 (not in PubChem): de novo / analog generation, and routing by confidence

Date: 2026-11-20. Scope: what can score on molecules whose answer is absent from PubChem, and how
to decide per molecule which channel to trust. Every number below was read on the cited page
(arXiv abstract/HTML, proceedings page, GitHub README, PyPI, Europe PMC record) during this
search. Where a page did not show something, the text says so. Reference keys like [R3] point to
the list at the end.

Context from `docs/research/synthesis.md`: class 3 currently scores 0 by construction; the public
rankers weight class 1/2 at 0.30/0.60, which leaves roughly 0.10 for class 3 if that mix holds.
Our metric is MRR@25 on the InChIKey first block, so a generated 2D structure only has to match
connectivity (stereo ignored), and rank 2-25 still earns 1/2 to 1/25.

---

## 1. Top 5 actionable ideas (ranked by expected gain / effort)

Rough arithmetic used for "expected gain": if class 3 is a fraction f of the ~400 molecules and a
channel puts the right answer in the top 10 for a fraction p of them at mean reciprocal rank r,
the board gains about f * p * r. With f = 0.10-0.20, p = 0.05-0.12 (best published top-10 on
MassSpecGym with the true formula) and r = 0.3-0.6, that is **+0.002 to +0.014 MRR**. That is
small but non-zero, and every other channel scores exactly 0 on these molecules. The
cost side is what generated candidates displace for class 1/2 molecules, which is why the gate
(idea 1) comes first.

| # | Idea | Expected gain | Effort | Why this rank |
|---|------|---------------|--------|---------------|
| 1 | **Novelty gate + tail-slot policy.** Train a small calibrated classifier (logistic or linear SVM + Platt, COSMIC-style) on our own CV folds to predict "answer is in our PubChem candidate set". Features: top fused score, gap to rank 2 and rank 5, calibrated/percentile score, number of PubChem candidates for the predicted formula (0 is a strong class-3 signal), best open-library cosine and matched peaks, MS2Query-style analog score. Use p(in DB) to decide how many of ranks 11-25 (or more) go to generated candidates. | Enables 2-4; protects class 1/2 | Low (features exist in our pipeline) | COSMIC shows a linear model on score gaps + calibrated score lifts ROC AUC from 0.40-0.55 (raw scores) to 0.82 [R11]; selective-prediction work on MassSpecGym finds cheap first-order confidence and retrieval-level uncertainty give the best risk-coverage, fingerprint-bit uncertainty does not [R13]. |
| 2 | **Formula-conditioned fast de novo generator, pretrained offline, inference in the notebook, only for gated molecules.** Best candidates: FRIGID-base (Apache-2.0, weights on Zenodo, 6.6 s/spectrum on an RTX 6000 Ada) or MS-BART (MIT, weights on Figshare, ~3 s/spectrum on an RTX 4090). Re-rank the samples with our forward-spectrum model / fingerprint ranker, dedupe by InChIKey first block, insert into the tail slots from idea 1. | +0.003 to +0.012 | Medium-high (port to offline T4, fine-tune on our timsTOF data) | Best published accuracy that has code and NIST-free weights. FRIGID (revised): 8.2-9.1% top-1, 9.8-12.2% top-10 on MassSpecGym; 13.3-14.2% / 20.2-25.3% on NPLIB1 [R3]. |
| 3 | **Analog-edit channel.** Find the nearest open-library analog (MS2Query on the GNPS library, or our DreaMS/embedding search), take the precursor Δm, enumerate edits that explain it (methylation, hydroxylation, hexose/deoxyhexose, acetyl, sulfate, glucuronide, de-/hydrogenation), place them with ModiFinder-style shifted-peak site scores or exhaustively on allowed atoms, optionally expand with BioTransformer. Rank by forward model. | +0.001 to +0.006 (no published top-k for this pipeline) | Medium | Cheap per molecule, no GPU, natural-product friendly. MS2Query finds a reliable analog for 35% of spectra, mean Tanimoto 0.63 to the truth, 0.85 above 600 Da [R9]. The weak point is getting the exact edit and site right; nobody reports exact-match rates for this. |
| 4 | **Scaffold-constrained generation from the analog (MADGEN-style).** When idea 3 finds a confident analog, feed its Murcko scaffold to a scaffold-conditioned generator instead of a predicted one. | Conditional; small | High (MADGEN weights are MassSpecGym/CANOPUS only, slow-ish) | MADGEN with an oracle scaffold reaches 10.5% top-1 / 12.4% top-10 on MassSpecGym vs 1.31% / 1.54% with its own scaffold retriever (scaffold retrieval accuracy 13.2%) [R4]. So the gain depends entirely on the analog's scaffold being right. |
| 5 | **Test-time tuning / domain fine-tune of the generator.** Fine-tune the idea-2 generator on spectra nearest to each query (TTT, [R5]) or, cheaper, once on our timsTOF training data before the competition. | +0.001 to +0.004 on top of idea 2 | High at test time; medium offline | TTT gives the best numbers among end-to-end SMILES transformers (MassSpecGym 3.16% top-1, 6.07% top-10; NPLIB1 12.88% / 31.32%), and widening the tuning pool from NPLIB1 to NPLIB1+MassSpecGym raised NPLIB1 top-1 from 12.21% to 17.28% [R5]. Per-query tuning time is not reported, so the 9 h budget is a real risk; do the domain fine-tune offline instead. |

Notes that cut across all five:
- **All published de novo numbers assume the true molecular formula.** We will have a predicted
  formula. Formula errors were the main failure mode in past CASMI (synthesis.md). Generate for
  the top 2-3 predicted formulas, or look at MARLIN (formula-free, 16.9% top-1 on NPLIB1), which
  has no code link on its arXiv page [R7].
- **Benchmarks are Orbitrap/QTOF, mostly [M+H]+.** Our test data is timsTOF with several adducts,
  so expect lower numbers than the tables. Multiple spectra per molecule should be merged or the
  generator sampled per spectrum and votes pooled (DiffMS ranks its 100 samples by frequency [R2]).
- **NPLIB1 numbers are the better proxy for natural products**, and they are 2-3x higher than
  MassSpecGym numbers for every method.

---

## 2. Class 3 methods

### 2.1 De novo generation: reported accuracy

Exact match is InChIKey (first block or full, depending on paper) with the true formula given.
"MSG" = MassSpecGym [R1]. Numbers are top-1 / top-10.

| Method | Year, venue | MSG top-1 / top-10 | NPLIB1 top-1 / top-10 | Notes |
|---|---|---|---|---|
| SMILES / SELFIES transformer, random generation (MSG baselines) | 2024, NeurIPS D&B [R1] | 0.00 / 0.00 | - | As tabulated in [R5], [R6]. |
| Spec2Mol | 2023, Commun. Chem. [R10] | 0.00 / 0.00 | 0.00 / 0.00 | Original encoder trained on NIST20 (repo README). |
| MIST + MSNovelist | MSNovelist 2022, Nat. Methods [R8] | 0.00 / 0.00 | 5.40 / 11.04 | Original MSNovelist: 25% top-1 on 3,863 GNPS spectra, 26% on CASMI 2016, with CSI:FingerID fingerprints [R8]. |
| MIST + Neuraldecipher | (baseline in [R2]) | 0.00 / 0.00 | 2.32 / 6.11 | |
| MADGEN (predicted scaffold) | 2025, ICLR [R4] | 1.31 / 1.54 | 2.10 / 2.39 | Oracle scaffold: MSG 10.5 / 12.4, CANOPUS 18.7 / 22.2. |
| DiffMS | 2025, ICML [R2] | 2.30 / 4.25 | 8.34 / 15.44 | 100 samples, ranked by frequency; ~131-160 s/spectrum. |
| MS-BART | 2025, NeurIPS [R6] | 1.07 / 1.11 | 7.45 / 10.99 | Best Tanimoto/MCES of its table; ~3 s/spectrum; with the *true* fingerprint 47.6% (MSG) and 73.5% (NPLIB1) top-1, so the fingerprint predictor is the bottleneck. |
| Test-time-tuned transformer | 2025 arXiv, ICLR 2026 [R5] | 3.16 / 6.07 | 12.88 / 31.32 | MIT code; extended tuning pool: NPLIB1 17.28% top-1. |
| FRIGID (revised, per repo README) | 2026, ICML [R3] | 8.21 / 9.82 (base); 9.05 / 12.23 (10 rounds) | 13.31 / 20.15; 14.16 / 25.27 | Earlier manuscript values (18.29% MSG, 25.03% NPLIB1 top-1) are marked superseded because the MSG MIST encoder had been trained with synthetic spectra chosen using test-set formula information. The arXiv v3 abstract still says ">18%". |
| DualLGD | 2026 arXiv preprint [R12] | 23.89 top-1 | 34.37 top-1 | Abstract numbers only, no top-10 seen. Built in the DiffMS lineage; check whether it uses the MIST "aug" encoder that FRIGID flagged as leaky before trusting these. |
| MARLIN (no formula) | 2026 arXiv, IEEE BIBM [R7] | - | 16.9 top-1 | No code link on the arXiv page. |
| MassGenie | 2021, Biomolecules [R14] | - | - | 49/93 (53%) correct on a CASMI set, <=500 Da, trained on ~6M in-silico fragment sets; no MSG/NPLIB1 numbers. Not a realistic option. |

What this means for us:
- The realistic ceiling for a generator under our conditions is roughly **5-12% top-10 on
  MassSpecGym-like data, 15-30% on NPLIB1-like data**, minus formula and instrument-shift losses.
- The fingerprint encoder is the bottleneck (MS-BART: 1% → 48% top-1 with the true fingerprint).
  Our existing fingerprint model could stand in for MIST as the encoder for MS-BART/FRIGID-style
  decoders, which are trained on fingerprint→molecule pairs and need no spectra.
- Inference-time refinement with a forward model works (FRIGID: log-linear gain with compute;
  ICEBERG flags inconsistent fragments for remasking [R3]). We already have a forward model for
  ranking, so the same model can re-rank generator samples.
- Speed on a T4 (not measured by anyone): FRIGID-base and MS-BART are the only ones fast enough
  to run on all ~400 molecules. DiffMS at ~130-160 s/spectrum on a modern GPU is only
  feasible on a gated subset with fewer samples.

### 2.2 Analog-based generation

No paper found reports top-k exact-match accuracy for "find analog → edit → rank". The tools
below are building blocks.

- **MS2Query** [R9]: random forest on MS2DeepScore/Spec2Vec features over the top 2000
  library preselections, score 0-1. Reliable analog for 35% of benchmark spectra, mean Tanimoto
  0.63; above 600 Da (no exact match in library) mean Tanimoto 0.85. README: score > 0.7 "many
  good analogues and exact matches", 0.6-0.7 use with caution, < 0.6 often discard. Library and
  model from GNPS (2021 snapshot), Apache-2.0, >2 GB download, runs locally.
- **ModiFinder** [R15]: given a known analog and the unknown's spectrum, aligns peaks, uses
  shifted vs unshifted fragments to score each atom of the analog as the modification site. No
  accuracy figures in the abstract. PyPI package, **Academic Software License (UCR)**,
  non-commercial only; check Kaggle's open-licence rule before shipping it in a submission.
- **Propagated nearest-neighbour suspect library** [R16]: 87,916 MS/MS spectra of unannotated
  "suspects" connected in molecular networks to annotated neighbours, with frequent Δm offsets.
  Useful as a list of real-world Δm edits and extra library entries. Downloadable through GNPS.
- **BioTransformer 3.0** [R17]: rule-based prediction of metabolic products (phase I/II, gut
  microbial, environmental, and since 3.0 endogenous compounds), multi-step chaining, reported
  40-50% more accurate than earlier versions. GPL-3 per the Bioconda recipe; Java jar that needs
  its `database/` and `supportfiles/` folders beside it. Mostly built around drug/xenobiotic
  metabolism, so its rule set fits natural-product glycosides, methylations, etc. only partly.
  Use as an optional candidate expander, not a core channel.
- **ESP** [R18]: an ensemble spectrum predictor for candidate ranking (not a generator).
  Trained on NIST20, **banned for us**.
- **DreaMS** [R19]: self-supervised spectrum transformer (Nat. Biotechnol. 2025); its embedding
  similarity serves library and analog search. A structure-generating "DreaMS-Mol" was announced
  as alpha only.

### 2.3 Scaffold-constrained generation

MADGEN is the only published scaffold-conditioned generator with MS benchmarks [R4]. The
oracle-vs-predicted gap (MSG 10.5% vs 1.31% top-1) says a correct scaffold is worth ~8x. A
confident analog from 2.2 that shares the scaffold is a cheap stand-in for the oracle. Weights:
MassSpecGym and CANOPUS checkpoints on Zenodo (MIT); the NIST23 model is not distributed.

### 2.4 Best expected MRR for a small time budget

1. FRIGID-base or MS-BART decoder driven by **our** fingerprint predictor, run only on gated
   molecules, samples re-ranked by our forward model. Best accuracy per GPU-second.
2. Analog-edit enumeration (CPU, seconds per molecule) for molecules with MS2Query-style analog
   score >= ~0.7 and |Δm| matching a known edit.
3. Skip DiffMS (too slow), Spec2Mol/ESP (NIST), MassGenie, MSNovelist (needs SIRIUS 6 fingerprints;
   the repo says it cannot be used directly without retraining, AGPL-3.0 [R8b]).

---

## 3. Routing / confidence methods

| Method | What it estimates | Numbers | Use for us |
|---|---|---|---|
| **COSMIC** [R11] | Confidence that the top CSI:FingerID hit is correct; linear SVM with fixed feature directions on calibrated E-value, score gaps to other candidates, explained intensity; Platt scaling. | ROC AUC 0.82 vs 0.40-0.55 for raw MetFrag/MAGMa+/CFM-ID/CSI:FingerID scores (CASMI); 57 correct hits at FDR < 10% on CASMI 2016 biomolecule DB; at 5% FDR 1,415 hits vs 52 for spectral library search (20 eV). Correct answer was absent for 22.7% (CV) and 17.3% (independent) of queries; the authors note those are the hardest to flag. FDR estimates were conservative; the score is not a probability. | Copy the recipe, not the software: SIRIUS/CSI:FingerID needs an online web service, account and licence [R20], so it cannot run on Kaggle. Train the same kind of model on our CV with our own features. |
| **SIRIUS confidence modes** [R21] | Two modes: exact structure vs "highly similar" (approximate). | No numbers on the page seen. | The "approximate" idea maps to our analog channel: high approximate / low exact confidence → spend tail slots on analog edits. |
| **Target-decoy / empirical Bayes FDR for spectral library search** [R22] | FDR of library matches via decoy spectra (Passatutto) or empirical Bayes. | On 70 public datasets, project-specific thresholds gave +139% annotations on average vs default GNPS settings (range -92% to +5705%). | Calibrate our open-library cosine/peak-count threshold for "trust library at rank 1" with decoys instead of the hand-picked cos >= 0.80, >= 4 peaks. |
| **MS2Query score** [R9] | Probability-like score that a library hit is an exact match or close analog. | Thresholds 0.7 / 0.6 from README; 35% of spectra get a reliable analog. | Input feature to the gate and the trigger for the analog-edit channel. |
| **Selective prediction for MS/MS retrieval** [R13] | Abstain vs answer on MassSpecGym retrieval; compares input-level, fingerprint-level and retrieval-level uncertainty, with distribution-free risk control. | Abstract gives no numbers. Retrieval-level total uncertainty is the strongest rejection signal; first-order confidence (margin, max prob) is a strong cheap baseline; fingerprint-bit uncertainty is a poor proxy; Bayesian epistemic estimates do worse. | Use rank-level features (softmax over candidates, margin, entropy) in the gate, skip MC-dropout on fingerprint bits. |
| **Objective mismatch in retrieval** [R23] | Not a confidence method; shows the best fingerprint predictors are the weakest retrievers (Pareto front). | MSG HR@1: contrastive Fp-Cos transformer 18.50% vs MIST 14.64%, JESTR 15.13%. | Reminder that fingerprint quality ≠ ranking quality; the gate should use ranking scores. |
| **De novo vs database score comparison** (peptide idea, via [R24]) | If the best de novo score beats the best database candidate's score, the answer is probably not in the DB. | No small-molecule numbers found. | Cheap extra gate feature once a generator exists: forward-model score of best generated vs best PubChem candidate. Untested for small molecules. |

Our own, untested gate signals (not from the literature, listed so they get tested in CV):
predicted formula has 0 or very few PubChem isomers; best PubChem candidate's forward-model
score is far below the typical score for class-1 molecules of the same mass; best open-library
hit is an analog (|Δm| > 0.01 Da) with high similarity.

Suggested policy (to validate in CV, per novelty class):
- p(in DB) high → current pipeline untouched.
- p(in DB) medium → keep ranks 1-10, fill 11-25 with generated/analog candidates.
- p(in DB) low (e.g., no PubChem isomer for the formula) → generated/analog candidates from rank 1.

---

## 4. Code, weights, licence, NIST status

| Tool | Code | Weights | Licence | NIST status | Offline on Kaggle |
|---|---|---|---|---|---|
| FRIGID [R3] | github.com/coleygroup/FRIGID | Zenodo 23543494: DLM decoder + ICEBERG (CANOPUS, MSG); MIST encoders Zenodo 23303289 | Apache-2.0 (adapted from NVIDIA GenMol; ms-pred / MIST submodule licences not stated on README) | No NIST on README | Yes after offline packaging; 247M params; token-length NGBoost models must be trained yourself |
| DiffMS [R2] | github.com/coleygroup/DiffMS | Zenodo 23542112 (DiffMS), 23303289 (MIST `mist_{canopus,msg}_{noaug,aug}`) | MIT | No NIST on README. Avoid `mist_msg_aug` for evaluation (FRIGID README: synthetic spectra chosen with test formulas) | Yes but slow |
| MS-BART [R6] | github.com/OpenDFM/MS-BART | Figshare: final model + 4M-pair pretrained model + MIST per dataset | MIT | Paper: no NIST used | Yes; ~3 s/spectrum on RTX 4090 |
| TTT transformer [R5] | github.com/rxn4chemistry/MultimodalAnalytical (branch ttt-msms) | Not stated in paper text seen | MIT | Pretrained on simulated spectra (CFM-ID 4.0, ICEBERG, SCARF); simulator training data not checked | Yes; TTT time per query not reported |
| MADGEN [R4] | github.com/HassounLab/MADGEN | Zenodo 17115068: MSGym and CANOPUS models | MIT | NIST23 model not distributed; use MSG/CANOPUS only | Yes |
| DualLGD [R12] | github.com/du-lab-data-science/DualLGD | Zenodo 20281201 | MIT | None on README | Untested |
| MARLIN [R7] | No link seen | - | - | - | - |
| MSNovelist [R8, R8b] | github.com/meowcat/MSNovelist | Not described | AGPL-3.0 | Depends on SIRIUS fingerprints | No (needs SIRIUS 6 data / retraining) |
| Spec2Mol [R10] | github.com/KavrakiLab/Spec2Mol | - | - | **Encoder trained on NIST20 → banned** | - |
| ESP [R18] | github.com/HassounLab/ESP | Trained model in repo | - | **NIST20 → banned** | - |
| MS2Query [R9] | github.com/iomega/ms2query | Zenodo 6124552 (pos), 7104184 (neg); GNPS 2021 | Apache-2.0 | GNPS, no NIST mentioned | Yes (>2 GB files) |
| ModiFinder [R15] | pypi `modifinder` | - | Academic Software License (UCR), non-commercial | n/a | Yes; licence may block use in a prize submission |
| BioTransformer 3.0 [R17] | bitbucket wishartlab (jar), Bioconda | Rule base shipped | GPL-3 (Bioconda); environmental module needs EnviPath licence for commercial use | n/a | Needs Java in the notebook (not checked) |
| COSMIC / SIRIUS [R11, R20] | In SIRIUS >= 4.8 | Server-side | Account + licence since v5 | Not checked | **No** (web service) |
| DreaMS [R19] | dreams-docs.readthedocs.io | Released | Not checked | GNPS/MassIVE spectra | Yes |

---

## 5. References

- [R1] Bushuiev R., ..., Pluskal T. "MassSpecGym: A benchmark for the discovery and identification of molecules." NeurIPS 2024 Datasets & Benchmarks. https://proceedings.neurips.cc/paper_files/paper/2024/hash/c6c31413d5c53b7d1c343c1498734b0f-Abstract.html (arXiv 2410.23326)
- [R2] Bohde M., Manjrekar M., Wang R., Ji S., Coley C.W. "DiffMS: Diffusion Generation of Molecules Conditioned on Mass Spectra." ICML 2025. https://arxiv.org/abs/2502.09571 ; code https://github.com/coleygroup/DiffMS
- [R3] Bohde M., Liu H., Manjrekar M., Lederbauer M., Ji S., Wang R., Coley C.W. "FRIGID: Scaling Diffusion-Based Molecular Generation from Mass Spectra at Training and Inference Time." ICML 2026, PMLR 306:8948-8969. https://proceedings.mlr.press/v306/bohde26a.html ; arXiv 2604.16648 (v3, 25 Oct 2026) https://arxiv.org/abs/2604.16648 ; revised numbers in https://github.com/coleygroup/FRIGID
- [R4] Wang Y., Chen X., Liu L., Hassoun S. "MADGEN: Mass-Spec attends to De Novo Molecular generation." ICLR 2025. https://arxiv.org/abs/2501.01950 ; https://proceedings.iclr.cc/paper_files/paper/2025/hash/369b98cf81d9ee544f64f1784049e44f-Abstract-Conference.html ; code https://github.com/HassounLab/MADGEN
- [R5] Mismetti L., Alberts M., Krause A., Graziani M. "Test-Time Tuned Language Models Enable End-to-end De Novo Molecular Structure Generation from MS/MS Spectra." arXiv 2510.23746 (v2 Jan 2026), ICLR 2026. https://arxiv.org/html/2510.23746v2
- [R6] Han Y., Wang P., Yu K., Chen X., Chen L. "MS-BART: Unified Modeling of Mass Spectra and Molecules for Structure Elucidation." NeurIPS 2025. https://arxiv.org/abs/2510.20615 ; code https://github.com/OpenDFM/MS-BART
- [R7] Che X., Du X., Xu D. "MARLIN: De Novo Molecular Structure Elucidation from Tandem Mass Spectra without a Ground-Truth Formula." arXiv 2607.04774 (v2 Oct 2026), extended version of IEEE BIBM 2026 paper. https://arxiv.org/abs/2607.04774
- [R8] Stravs M.A., Dührkop K., Böcker S., Zamboni N. "MSNovelist: de novo structure generation from mass spectra." Nature Methods 19, 865-870 (2022). https://www.nature.com/articles/s41592-022-01486-3 (PMC9262714)
- [R8b] MSNovelist repository README. https://github.com/meowcat/MSNovelist
- [R9] de Jonge N.F., ..., van der Hooft J.J.J., Huber F. "MS2Query: reliable and scalable MS2 mass spectra-based analogue search." Nature Communications 14, 1752 (2023). https://doi.org/10.1038/s41467-023-37446-4 ; code https://github.com/iomega/ms2query
- [R10] Litsa E.E., Chenthamarakshan V., Das P., Kavraki L.E. "An end-to-end deep learning framework for translating mass spectra to de-novo molecules." Communications Chemistry 6, 132 (2023). https://doi.org/10.1038/s42004-023-00932-3 ; NIST20 statement in https://github.com/KavrakiLab/Spec2Mol
- [R11] Hoffmann M.A., ..., Böcker S. "High-confidence structural annotation of metabolites absent from spectral libraries." Nature Biotechnology 40, 411-421 (2022; online Oct 2021). https://doi.org/10.1038/s41587-021-01045-9 ; preprint https://www.biorxiv.org/content/10.1101/2021.03.18.435634
- [R12] Che X., Du X., Xu D. "Unlocking High-Fidelity Molecular Generation from Mass Spectra via Dual-Stream Line Graph Diffusion." arXiv 2605.07048 (May 2026). https://www.alphaxiv.org/abs/2605.07048 ; code https://github.com/du-lab-data-science/DualLGD
- [R13] Jürgens M., De Waele G., Rakhshaninejad M., Waegeman W. "When should we trust the annotation? Selective prediction for molecular structure retrieval from mass spectra." arXiv 2603.10950 (v2 Aug 2026). https://arxiv.org/abs/2603.10950
- [R14] Shrivastava A.D., Swainston N., Samanta S., Roberts I., Wright Muelas M., Kell D.B. "MassGenie: A Transformer-Based Deep Learning Method for Identifying Small Molecules from Their Mass Spectra." Biomolecules 11, 1793 (2021). https://doi.org/10.3390/biom11121793
- [R15] Zare Shahneh M.R., Strobel M., ..., Petras D., Wang M. "ModiFinder: Tandem Mass Spectral Alignment Enables Structural Modification Site Localization." J. Am. Soc. Mass Spectrom. 35(11), 2564-2578 (2024). https://doi.org/10.1021/jasms.4c00061 ; package https://pypi.org/project/modifinder/
- [R16] Bittremieux W., ..., Wang M., Dorrestein P.C. "Open access repository-scale propagated nearest neighbor suspect spectral library for untargeted metabolomics." Nature Communications 14, 8488 (2023). https://doi.org/10.1038/s41467-023-44035-y
- [R17] Wishart D.S., et al. "BioTransformer 3.0 - a web server for accurately predicting metabolic transformation products." Nucleic Acids Research 50(W1), W115-W123 (2022). https://doi.org/10.1093/nar/gkac313 ; licence/packaging https://bioconda.github.io/recipes/biotransformer/README.html
- [R18] Li X., Chen Y.Z., Kalia A., Zhu H., Liu L., Hassoun S. "An Ensemble Spectral Prediction (ESP) model for metabolite annotation." Bioinformatics 40(8), btae490 (2024). https://pubmed.ncbi.nlm.nih.gov/39180771/
- [R19] Bushuiev R., Bushuiev A., Samusevich R., Brungs C., Sivic J., Pluskal T. "Self-supervised learning of molecular representations from millions of tandem mass spectra using DreaMS." Nature Biotechnology (2025). https://dreams-docs.readthedocs.io/ ; https://theanalyticalscientist.com/issues/2025/articles/august/living-the-dreams/
- [R20] SIRIUS documentation, administrator/technical page (internet, login and licence servers required for CSI:FingerID). https://v6.docs.sirius-ms.io/admins/
- [R21] Bright Giant, "SIRIUS Features" (exact vs approximate confidence modes). https://bright-giant.com/sirius-features/
- [R22] Scheubert K., Hufsky F., Petras D., Wang M., Nothias L.F., Dührkop K., Bandeira N., Dorrestein P.C., Böcker S. "Significance estimation for large scale metabolomics annotations by spectral matching." Nature Communications 8, 1494 (2017). https://doi.org/10.1038/s41467-017-01318-5
- [R23] De Waele G., Wydmuch M., Dembczyński K., Kotłowski W., Waegeman W. "On objective mismatch in molecular retrieval from tandem mass spectrometry." arXiv 2602.16507 (v2). https://www.alphaxiv.org/abs/2602.16507
- [R24] "Protein identification with deep learning: from abc to xyz" (DeepNovo discussion of de novo vs database scores). arXiv 1710.02765. https://arxiv.org/pdf/1710.02765 (seen only as a search snippet; treat as a pointer, not evidence)

Caveats on verification: [R11] numbers come from the bioRxiv full text, not the journal PDF.
[R12] and [R7] are preprints read at abstract level. [R19] details come from the docs page and a
trade-press article, not the paper. Authors abbreviated with "..." were not all visible on the
pages read.
