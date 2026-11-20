# Novelty class 1: spectral library matching when the answer has public reference spectra

Scope: hidden-test molecules whose structure *does* have reference MS/MS in the public training libraries,
possibly on another instrument, collision energy (CE) or adduct. Target: MRR@25 on InChIKey first block.
Query side: timsTOF (Bruker), pos/neg ESI, 10 adduct types, several CEs per molecule.
Constraint: no NIST library data and no models trained on NIST.

Verification note: every claim below is tied to a source that was opened (full text, abstract via Europe PMC,
publisher page, or code repository) or seen in search-result text during this review (2026-11-20).
Where a detail could only be partly checked it is marked **(partial)**. Licences were read from the GitHub API.

---

## 1. Top 5 actionable ideas (ranked by expected gain / effort for our setting)

| # | Idea | Why it should help here | Effort | Evidence |
|---|------|------------------------|--------|----------|
| 1 | **Score at the structure level, not the spectrum level.** Search every query spectrum of a molecule (all CEs, all adducts) against *all* library spectra, group hits by InChIKey-14, and aggregate (max, top-k mean, count of supporting spectra). Search against the full multi-CE library rather than only CE-matched entries, and add one merged pseudo-spectrum per (structure, adduct, polarity) to the library and to the query side. | COSMIC authors found that restricting library spectra to the "correct" CE gave annotation rates and separation that were substantially worse than searching a combined library. Merged multi-CE spectra are now standard in MSnLib and explained more chemistry than single-CE spectra in mineMS2. MRR only cares about the structure rank, so per-structure aggregation matches the metric. | Low | [Hoffmann 2022], [Brungs 2025], [mineMS2 2025] |
| 2 | **Use entropy similarity (Flash entropy) as the base scorer, with a precursor-mass filter derived from all 10 adduct hypotheses.** Run identity search per polarity, plus open/neutral-loss/hybrid modes from the same index for near-misses. Tune intensity weighting (weighted entropy vs. Enveda-style m/z-frequency weights) on a timsTOF hold-out. | Entropy beat 42 alternative similarity measures, dot product included, on 434k queries and is robust to noise ions. Flash entropy queries ~1M spectra in under 1 ms per spectrum, so all-vs-all at the structure level is cheap. The weighting work is from the host company's own group. | Low | [Li 2021], [Li & Fiehn 2023], [Engler Hart 2024] |
| 3 | **Add a learned, condition-robust similarity and fuse it with entropy:** MS2DeepScore 2.0 (cross-polarity, precursor m/z as metadata, NIST-free training) and/or DreaMS embeddings (SSL on GeMS, contrastive head fine-tuned on MoNA). Fine-tune MS2DeepScore on our own timsTOF-vs-other-instrument pairs and include adduct as metadata. | Classic cosine and entropy assume similar acquisition conditions and are sensitive to polarity, instrument and CE. MS2DeepScore 2.0 works across polarity, and adding adduct type as input "notably improved" accuracy in the authors' ablation. A 2025 benchmark names CE as a major source of error for learned similarity, so fine-tuning on our CE mix is the obvious lever. | Medium | [de Jonge 2025 MS2DS2], [Bushuiev 2025 DreaMS], [Strobel 2025] |
| 4 | **Train a calibrated "is the top library hit right?" gate (MS2Query-style reranker).** Features: best entropy, gap to rank-2 structure, matched-peak count/fraction, number of query spectra and CEs supporting the hit, MS2DeepScore/DreaMS agreement, precursor ppm error, neighbourhood consistency (do chemically similar library molecules also score well?). Calibrate the FDR on a timsTOF hold-out (second-rank decoy method or target-decoy) and use the probability to blend library and in silico candidates, not as a hard cutoff. | MS2Query's random forest over 5 such features mainly helped by removing bad matches. Scheubert et al. showed that per-project thresholds raise annotation counts by +139% on average over default GNPS settings. The COSMIC authors show near-isomer pairs with cosine 0.85 to 0.997 that a raw-score threshold accepts with high confidence. | Medium | [de Jonge 2023 MS2Query], [Scheubert 2017], [Matsuda 2024], [Hoffmann 2022] |
| 5 | **Harmonise CE and instrument, and handle adducts explicitly.** (a) Prefer timsTOF library entries and mid-range CEs when aggregating, or give them a higher weight. (b) Learn a per-instrument CE offset; QTOF and Orbitrap HCD give near-identical spectra once HCD CE is set a few eV lower. (c) Optionally interpolate missing-CE library spectra. (d) Do same-adduct search first, then cross-adduct search through neutral-mass precursor filtering plus a learned similarity, because [M+Na]+ spectra are not shifted [M+H]+ spectra. | Interpolated CE spectra gave about 10% more correct IDs on 2,000 to 10,000 spectrum sets and helped across Q-TOF and Orbitrap. Mid-range CE (20 to 60 eV) gave the most repository matches. | Medium to high | [King 2022], [Szabó 2020], [Metabolites 2018 two-library study] **(partial)**, [JASMS 2026] **(partial)**, [Analytical Scientist 2025] |

Cheap baseline order: idea 2, then 1, then 4 (the gate is needed anyway for fusion with the
fingerprint/PubChem route), then 3, then 5.

---

## 2. Methods with references

### 2.1 Hand-crafted spectral similarity

- **Spectral entropy similarity.** Li et al. 2021 (Nature Methods). Entropy similarity outperformed 42 alternative
  algorithms, dot product included, for 434,287 query spectra searched against NIST20. It stayed robust as noise
  ions were added. On 37,299 natural-product spectra, FDR was below 10% at entropy similarity 0.75. Algorithm only,
  with no trained weights. The *benchmark* library was NIST20, but the method itself carries no NIST data.
  Code: github.com/YuanyueLi/SpectralEntropy and the `ms_entropy` package (MSEntropy repo, Apache-2.0).
  **Use:** default first-pass scorer, and a starting gate threshold of about 0.75 that we must recalibrate on timsTOF.
- **Flash entropy search.** Li & Fiehn 2023 (Nature Methods). More than 10,000 times faster than earlier entropy search.
  Queries 1 billion spectra in under 2 s. Median below 1 ms per query against the 1M-spectrum MassBank.us library,
  versus about 0.6 s for BLINK. Supports identity, open, neutral-loss and hybrid search from one index; for hybrid
  search it is 1,500 times faster than matchms. Apache-2.0 (github.com/YuanyueLi/FlashEntropySearch, Zenodo 7972082).
  **Use:** all-vs-all over 2.5M training spectra in minutes, which makes structure-level aggregation (idea 1) practical.
- **Cosine vs. modified cosine vs. neutral-loss matching.** Bittremieux et al. 2022 (JASMS 33:1733-1744). On 10M
  small-molecule spectrum pairs, modified cosine beat both neutral-loss matching and plain cosine in every case, with
  performance depending on modification site and compound class. BSD-3 code.
  **Use:** modified cosine as an extra feature for analogue/near-miss cases (salts, adduct-shifted precursors).
- **Intensity / m/z weighting.** Engler Hart, Kind, Dorrestein, Healey, Domingo-Fernández 2024 (JASMS; Enveda authors).
  Weights that raise low-intensity peaks and account for how often an m/z occurs in the library help annotation with
  modified cosine, entropy and fidelity. The authors also show cases where weighting hurts. MIT code
  (enveda/weighting-spectral-similarity). **Use:** a tuning knob, chosen on the timsTOF hold-out.
- **Hybrid search (delta-mass shifting).** Moorthy et al. 2017 (Anal. Chem. 89:13261) introduced the small-molecule
  Hybrid Similarity Search, which matches fragment ions plus neutral losses shifted by the precursor mass difference.
  Cooper et al. 2019 (Anal. Chem. 91) applied it to metabolites that have library "cognates" differing in one region.
  Concept only; the reference implementation ships with NIST MS Search. Flash entropy has an open-source hybrid mode.
  **Use:** wrong-adduct or in-source-modified cases where the precursor does not match but the structure is in the library.

### 2.2 Learned similarity / embeddings

- **MS2DeepScore (v1).** Huber et al. 2021 (J. Cheminform.). Siamese network trained on more than 100k spectra of about
  15k compounds. Tanimoto RMSE about 0.15 on 500 unseen compounds, about 0.1 on the subset selected by Monte-Carlo-dropout
  uncertainty. Beats classic scores at retrieving chemically related pairs.
- **MS2DeepScore 2.0.** de Jonge et al. (bioRxiv 10.1101/2024.03.25.586580, v. 22 Jul 2025). The PyPI page lists a
  2026 Nature Communications version, which could not be opened **(partial)**. Predicts Tanimoto similarity within and
  *across* ionisation modes, using precursor m/z and ionisation mode as metadata inputs. Adding adduct type also
  "notably improved" performance, while one-hot instrument type did not. The shipped model leaves adduct out because
  adducts are often unknown; our adducts are given, so a fine-tune with adduct input is a real opportunity. Includes an
  "Embedding Evaluator" CNN that predicts per-spectrum error, which we can use as a gate feature. Training data: GNPS,
  MassBank EU, MoNA and MSnLib, with **no NIST**. Model: Zenodo 10.5281/zenodo.12628368. Code Apache-2.0
  (matchms/ms2deepscore), with mzmine integration.
- **Spec2Vec.** Huber et al. 2021 (PLoS Comput. Biol. 17:e1008724). Word2Vec over peaks, trained on GNPS (about 13k
  molecules). Correlates better with structural similarity than cosine and improves library matching. Apache-2.0.
  Mostly superseded by MS2DeepScore, but cheap to add as a feature.
- **MS2Query.** de Jonge et al. 2023 (Nat. Commun. 14:1752). Preselects the top 2,000 library spectra by MS2DeepScore,
  then reranks with a random forest over 5 features: Spec2Vec, query precursor m/z, precursor m/z difference, and
  weighted-average MS2DeepScore over 10 chemically similar library molecules, among others. Outputs a 0-1 score; the
  case studies used a 0.633 threshold. Beat cosine, modified cosine and MS2DeepScore on both exact-match and analogue
  test sets; the main gain came from removing bad matches. Trained on cleaned GNPS spectra; NIST appears only as the
  SRM 1950 plasma *sample*. Apache-2.0. **Use:** template for our gate/reranker (idea 4); retrain on our library.
- **DreaMS.** Bushuiev et al. 2025 (Nature Biotechnology, 10.1038/s41587-025-02663-3). Transformer pre-trained
  self-supervised on GeMS, millions of unannotated MassIVE/GNPS spectra, by predicting masked peaks and retention
  order. Fine-tuned heads for spectral similarity, fingerprints, properties and fluorine. MIT licence; weights on
  Zenodo (10997887) and Hugging Face. NIST status, from the repo: the SSL backbone (`ssl_model.ckpt`) has no NIST.
  The default embedding model (`embedding_model.ckpt`, a ContrastiveHead) is, per `dreams/training/fine_tune.sh`,
  contrastively fine-tuned on `MoNA_A_Murcko_split_neighbours_[M+H]+`. `dreams/definitions.py` also defines a NIST20
  data path, used for other tasks. **Avoid any fine-tuned DreaMS checkpoint other than the SSL backbone or the MoNA
  contrastive head unless its training data is confirmed.** Caveat: that contrastive head saw only [M+H]+.
- **LSM-MS2** (Matterworks; arXiv 2510.26715, 2025). On MassSpecGym, top-1 spectral identification accuracy was
  0.739 per spectrum, against 0.725 for cosine and 0.726 for DreaMS, with a coverage ceiling of 0.785. Note how
  small the learned-model gain over plain cosine is for exact library matching. Its retrieval library includes
  **NIST23**, it is patented, and no weights are released, so it is **not usable**. Included only as evidence that
  cosine is a strong baseline for in-library identification.
- **Benchmark caution.** Strobel et al. 2025 (BMC Bioinformatics 26). Leakage-aware benchmark (GNPS + MassBank,
  189,467 spectra, 28,132 structures). Highlights **collision energy as a major source of prediction error** for ML
  similarity, and shows that training methods using instrument, CE and adduct information change performance.

### 2.3 Cross-instrument and cross-CE matching

- **CE interpolation.** King et al. 2022 (JCIM). Interpolating library spectra at unreported CEs from as few as three
  measured CEs gave about 10% more correct identifications on 2,000 to 10,000 spectrum sets. It also improved matching
  across instrument types (Agilent Q-TOF vs Orbitrap Elite) and at high CE (50 to 90 eV).
- **Combined-CE library beats CE-restricted library.** Hoffmann et al. 2022 (COSMIC, Nat. Biotechnol.), Methods: when
  library spectra were restricted to the "correct" CE (closest within 15 to 25 eV for 20 eV queries), both annotation
  rates and separation were substantially worse than with the combined library (data not shown). This supports
  idea 1: do not filter the library by CE.
- **Merged spectra.** MSnLib (Brungs et al. 2025, Nature Methods) provides per-CE merged spectra, an all-energy
  merged spectrum and an MSn-tree pseudo-MS2. More than 2.3M spectra of about 30k compounds on Orbitrap ID-X, open
  (Zenodo 11163380). mineMS2 (2025, PMC12291297) reported that merged spectra explained more ChemOnt classes than
  single-energy spectra (48% vs 23% of concepts). It also warns that merging with high-CE spectra can drown out
  diagnostic low-CE fragments. **Use:** keep per-CE spectra *and* a merged spectrum, and let the aggregator pick.
- **Instrument CE offsets.** Szabó et al. 2020 (J. Mass Spectrom., real.mtak.hu/138822; peptides, Bruker QTOF vs
  Q-Exactive) found that HCD set a few eV lower than QTOF CID gives nearly identical spectra **(partial; peptide data)**.
  The Metabolites 2018 two-library study (QqTOF vs Orbitrap, PMC6359582) found CE 20-50 eV on the QqTOF and 30-60 NCE
  on the Orbitrap most useful, with cross-library true-positive rates of about 88 to 92% **(partial)**. The JASMS 2026
  paper "Evaluating the Effects of Acquisition and Search Parameters on Repository-Scale MS/MS Matching"
  (10.1021/jasms.6c00332) found CE had a much larger effect on spectra than other factors, with midrange values best
  **(seen in search results only)**.
- **timsTOF specifics.** PASEF MS/MS is ion-mobility filtered, so co-isolated fragments are reduced and spectra are
  cleaner than conventional DDA (Bruker application material, vendor source). There is no peer-reviewed
  timsTOF-vs-Orbitrap small-molecule library-matching study that we could find. We need our own measurement on the
  ~1.15M timsTOF training spectra (query timsTOF, library restricted to non-timsTOF, same InChIKey).

### 2.4 Adduct handling

- MS2DeepScore 2.0 ablation: adduct type as model input improves similarity prediction (above).
- [M+Na]+ MS/MS is not a mass-shifted [M+H]+ spectrum, and direct cross-adduct library matching gives low similarity
  scores (The Analytical Scientist, 2025, trade-press interview; seen in search results; page returned 403).
- Practical rule from these: (1) match within the same adduct and polarity first; (2) for structures with no
  same-adduct library spectrum, compute the neutral mass from the stated adduct and filter library spectra of *any*
  adduct by neutral mass; (3) score with a learned similarity (MS2DeepScore 2.0 handles polarity) and hybrid/modified
  cosine rather than plain entropy.

### 2.5 Confidence / when to trust a library hit

- **Target-decoy and empirical Bayes FDR for spectral matching.** Scheubert et al. 2017 (Nat. Commun.), 70 GNPS
  datasets. Settings must be tuned per project; tuned thresholds raised annotations by +139% on average (range
  -92% to +5705%) versus GNPS defaults. Fragmentation-tree decoys via Passatutto.
- **Second-rank decoy method.** Matsuda 2024 (Mass Spectrometry, Tokyo). Using rank-2 hits as decoys gave the FDR
  estimate closest to the true 0.05, compared with polarity-switching, mirroring and sampling decoys. Trivial to
  implement and a good fit for our setting.
- **MS2Query score threshold** (0.633 in its case studies) and the **MS2DeepScore 2.0 Embedding Evaluator**: learned
  reliability signals.
- **COSMIC** (Hoffmann et al. 2022): kernel-density P-value plus a directional SVM over features such as score gap to
  other candidates and explained intensity. It targets in silico hits, but its feature set carries over to a library
  gate. It also documents structurally different pairs with merged-spectrum cosine of 0.86 to 0.997. A pure score
  threshold will accept such errors, so the gate needs rank-gap and multi-spectrum consistency features.
- **Library hygiene.** de Jonge et al. 2024 (J. Cheminform. 16:88), matchms cleaning pipeline: metadata harmonisation,
  adduct/precursor consistency checks, annotation validation. Wrong library annotations cap class-1 accuracy, so clean
  first.

### 2.6 What CASMI did with library search

- **CASMI 2016** (Schymanski et al. 2017, J. Cheminform. 9:22). Category 3 ("full information", where spectral
  libraries and metadata were allowed) reached about 70% top-1 with candidates in the top 10 in over 80% of challenges.
  Category 2 (in silico fragmentation only) reached about 30% top-1. Category 3 was won by Team Kind (MS-FINDER) with
  76% challenge wins. Lesson: when references exist, library/metadata evidence beats in silico by a wide margin.
- **CASMI 2013** (Schymanski & Neumann, Metabolites 2013): "no automated method could compete with the power of
  spectral searching" for the category where library spectra applied.
- **CASMI 2022** (Fiehn lab; 500 compounds, raw pos/neg LC-MS/MS, InChIKey first block scored). The challenge was
  built around compounds mostly not in public libraries. The FIORA paper notes only 2 CASMI 2022 compounds could be
  partially annotated with the MS-DIAL library. The official results page returned HTTP 530 during this review, so
  per-team library methods could not be verified. CASMI 2022 offers little class-1 guidance.

---

## 3. Open code / weights and NIST status

| Tool | Type | Licence | Weights | Trained on NIST? | Notes |
|------|------|---------|---------|------------------|-------|
| ms_entropy / FlashEntropySearch | algorithm | Apache-2.0 | none needed | n/a (benchmarked on NIST20, carries no NIST data) | identity, open, neutral-loss and hybrid modes; GPU optional |
| matchms (cosine, modified cosine, cleaning) | algorithm / library | Apache-2.0 | none | n/a | library cleaning pipeline (de Jonge 2024) |
| bittremieux/cosine_neutral_loss | algorithm | BSD-3-Clause | none | n/a | reference implementations |
| enveda/weighting-spectral-similarity | preprocessing | MIT | none | check: library-frequency weights must be recomputed on *our* library | Enveda authors |
| MS2DeepScore 2.0 | learned similarity | Apache-2.0 | Zenodo 12628368 | **No** (GNPS, MassBank EU, MoNA, MSnLib) | cross-polarity; Embedding Evaluator; retrainable |
| Spec2Vec | learned similarity | Apache-2.0 | Zenodo (GNPS models) | **No** (GNPS) | cheap feature |
| MS2Query | reranker | Apache-2.0 | downloadable models | **No** (GNPS) | retrain on our library for a fair hold-out |
| DreaMS SSL backbone | foundation model | MIT | Zenodo 10997887 / HF | **No** (GeMS, unlabelled MassIVE) | |
| DreaMS `embedding_model.ckpt` | contrastive head | MIT | auto-download | **No** per repo script (MoNA [M+H]+) **(partial: verified from training script, not paper text)** | NIST20 path exists in repo for other tasks; avoid other heads |
| LSM-MS2 | foundation model | patented, no release | none | library includes NIST23 | **not usable** |
| NIST MS Search hybrid search | software | proprietary | n/a | **NIST library** | **banned**; use Flash entropy hybrid mode instead |

Leakage caveat for validation: MS2DeepScore 2.0, Spec2Vec, MS2Query and DreaMS were trained on GNPS/MoNA/MassBank,
which overlap our 11 training libraries. For class 1 the answer structure is in the library anyway, so the overlap
is not a rule problem. It will inflate hold-out estimates of *learned* similarity versus entropy, though, so compare
both on a timsTOF hold-out whose structures are removed from the learned model's training set, or retrain.

---

## 4. Suggested experiment plan (class 1 only)

1. Build an index (Flash entropy) per polarity over cleaned training spectra. Keep per-spectrum metadata (instrument,
   CE, adduct, InChIKey-14) and add merged per-(structure, adduct) spectra.
2. Hold-out protocol that mimics class 1: take timsTOF molecules from training, keep their non-timsTOF spectra in the
   library, and drop their timsTOF spectra from it. Query with all timsTOF spectra of the molecule. Report MRR@25 and
   top-1, split by "same adduct present in library" vs not and by instrument of the best library spectrum.
3. Compare aggregators (max, top-3 mean, count-weighted, CE-weighted) and library filters (all CE vs CE-matched).
4. Add MS2DeepScore 2.0 and DreaMS scores, then the reranker/gate with features from section 2.5. Calibrate the gate
   with the second-rank method plus true labels on the hold-out. Feed the calibrated probability into the existing
   fusion with the fingerprint/PubChem route.

---

## 5. References

1. Li Y, et al., Fiehn O. *Spectral entropy outperforms MS/MS dot product similarity for small-molecule compound identification.* Nature Methods 18:1524-1531 (2021). https://doi.org/10.1038/s41592-021-01331-z
2. Li Y, Fiehn O. *Flash entropy search to query all mass spectral libraries in real time.* Nature Methods 20:1475-1478 (2023). https://doi.org/10.1038/s41592-023-02012-9 ; code https://github.com/YuanyueLi/FlashEntropySearch
3. Bittremieux W, et al. *Comparison of cosine, modified cosine, and neutral loss based spectrum alignment for discovery of structurally related molecules.* JASMS 33:1733-1744 (2022). https://pubmed.ncbi.nlm.nih.gov/35960544/ ; preprint https://doi.org/10.1101/2022.06.01.494370
4. Engler Hart C, Kind T, Dorrestein PC, Healey D, Domingo-Fernández D. *Weighting low-intensity MS/MS ions and m/z frequency for spectral library annotation.* JASMS (2024). https://doi.org/10.1021/jasms.3c00353 ; code https://github.com/enveda/weighting-spectral-similarity
5. Moorthy AS, Wallace WE, Kearsley AJ, Tchekhovskoi DV, Stein SE. *Combining fragment-ion and neutral-loss matching during mass spectral library searching.* Anal. Chem. 89:13261-13268 (2017). https://doi.org/10.1021/acs.analchem.7b03320
6. Cooper BT, Yan X, Simon Y, Tchekhovskoi DV, Mirokhin YA, Stein SE. *Hybrid search: a method for identifying metabolites absent from tandem mass spectrometry libraries.* Anal. Chem. 91 (2019). https://doi.org/10.1021/acs.analchem.9b03415
7. Huber F, van der Burg S, van der Hooft JJJ, Ridder L. *MS2DeepScore: a novel deep learning similarity measure to compare tandem mass spectra.* J. Cheminform. (2021). https://doi.org/10.1186/s13321-021-00558-4
8. de Jonge NF, Chekmeneva E, Schmid R, Joas D, Truong L-J, van der Hooft JJJ, Huber F. *Bridging polarities in metabolomics: cross-ionization mode chemical similarity prediction between tandem mass spectra* (MS2DeepScore 2.0). bioRxiv, version of 22 Jul 2025. https://doi.org/10.1101/2024.03.25.586580 ; code https://github.com/matchms/ms2deepscore ; model https://doi.org/10.5281/zenodo.12628368
9. Huber F, et al., van der Hooft JJJ. *Spec2Vec: improved mass spectral similarity scoring through learning of structural relationships.* PLoS Comput. Biol. 17:e1008724 (2021). https://doi.org/10.1371/journal.pcbi.1008724
10. de Jonge NF, et al., van der Hooft JJJ, Huber F. *MS2Query: reliable and scalable MS2 mass spectra-based analogue search.* Nat. Commun. 14:1752 (2023). https://doi.org/10.1038/s41467-023-37446-4
11. Bushuiev R, Bushuiev A, Samusevich R, Brungs C, Sivic J, Pluskal T. *Self-supervised learning of molecular representations from millions of tandem mass spectra using DreaMS.* Nature Biotechnology (2025, online 23 May). https://doi.org/10.1038/s41587-025-02663-3 ; code https://github.com/pluskal-lab/DreaMS (training script `dreams/training/fine_tune.sh`)
12. Bushuiev R, et al., Pluskal T. *MassSpecGym: a benchmark for the discovery and identification of molecules.* NeurIPS 2024 Datasets & Benchmarks. https://arxiv.org/abs/2410.23326
13. (Matterworks authors) *LSM-MS2: a foundation model bridging spectral identification and biological interpretation.* arXiv 2510.26715 (2025). https://arxiv.org/abs/2510.26715
14. Strobel M, Gil-de-la-Fuente A, Zare Shahneh MR, El Abiead Y, Bushuiev R, Bushuiev A, Pluskal T, Wang M. *An evaluation methodology for machine learning-based tandem mass spectra similarity prediction.* BMC Bioinformatics (2025). https://doi.org/10.1186/s12859-025-06194-1
15. King E, Overstreet R, Nguyen J, Ciesielski D. *Augmentation of MS/MS libraries with spectral interpolation for improved identification.* J. Chem. Inf. Model. (2022). https://doi.org/10.1021/acs.jcim.2c00620
16. Hoffmann MA, et al., Böcker S. *High-confidence structural annotation of metabolites absent from spectral libraries* (COSMIC). Nature Biotechnology 40(3) (2022). https://doi.org/10.1038/s41587-021-01045-9 ; full text PMC8926923
17. Brungs C, et al., Pluskal T. *MSnLib: efficient generation of open multi-stage fragmentation mass spectral libraries.* Nature Methods (2025). https://doi.org/10.1038/s41592-025-02813-0 ; data https://zenodo.org/record/11163380
18. *mineMS2: annotation of spectral libraries with exact fragmentation patterns* (2025). https://pmc.ncbi.nlm.nih.gov/articles/PMC12291297/ ; preprint https://chemrxiv.org/doi/pdf/10.26434/chemrxiv-2025-3c9z1-v3 **(seen in search results)**
19. Scheubert K, Hufsky F, Petras D, Wang M, Nothias L-F, Dührkop K, Bandeira N, Dorrestein PC, Böcker S. *Significance estimation for large scale metabolomics annotations by spectral matching.* Nat. Commun. (2017). https://doi.org/10.1038/s41467-017-01318-5
20. Matsuda F. *Data processing of product ion spectra: methods to control false discovery rate in compound search results for untargeted metabolomics.* Mass Spectrometry (Tokyo) 13:A0155 (2024). https://doi.org/10.5702/massspectrometry.a0155
21. de Jonge NF, Hecht H, Strobel M, Wang M, van der Hooft JJJ, Huber F. *Reproducible MS/MS library cleaning pipeline in matchms.* J. Cheminform. 16:88 (2024). https://doi.org/10.1186/s13321-024-00878-1
22. Schymanski EL, et al. *Critical Assessment of Small Molecule Identification 2016: automated methods.* J. Cheminform. 9:22 (2017). https://doaj.org/article/013056657b734f69b3d71c7aa087fc60
23. Schymanski EL, Neumann S. *CASMI: and the winner is...* Metabolites 3(2):412 (2013). https://doi.org/10.3390/metabo3020412
24. CASMI 2022 contest and results pages (Fiehn lab, UC Davis). https://fiehnlab.ucdavis.edu/casmi ; https://fiehnlab.ucdavis.edu/casmi/casmi-2022-results (HTTP 530 at time of review; content seen only in search snippets)
25. FIORA authors. *FIORA: local neighborhood-based prediction of compound mass spectra from single fragmentation events.* Nat. Commun. (2025). https://www.nature.com/articles/s41467-025-57422-4 (CASMI 2022 library-coverage remark; seen in search results)
26. (Luxembourg / Eawag authors). *Annotating nontargeted LC-HRMS/MS data with two complementary tandem mass spectral libraries.* Metabolites (2018). https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6359582/ (seen in search results; authors and year not verified)
27. Szabó D, et al. *Collision energies on QTof and Orbitrap instruments: how to make proteomics measurements comparable?* J. Mass Spectrom. (2020). https://pubmed.ncbi.nlm.nih.gov/33277714/ (seen in search results)
28. *Evaluating the effects of acquisition and search parameters on repository-scale MS/MS matching.* JASMS 37(11):2922 (2026). https://doi.org/10.1021/jasms.6c00332 (seen in search results only)
29. *Why adduct choice matters in tandem mass spectrometry.* The Analytical Scientist (Sept 2025). https://theanalyticalscientist.com/issues/2025/articles/september/why-adduct-choice-matters-in-tandem-mass-spectrometry/ (trade press; seen in search results)
