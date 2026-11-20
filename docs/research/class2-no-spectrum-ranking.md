# Class 2: ranking database candidates for compounds without reference spectra

Date: 2026-11-20. Scope: novelty class 2 only. The answer is in PubChem or COCONUT but has no public
reference spectrum. The focus is on priors that are **not** documentation or citation counts.
Reference keys in square brackets point to the list at the end. **[UNVERIFIED]** marks a claim I
could not confirm from a primary source in this session. "(prior review)" marks numbers that come from
`docs/research/literature-review.md` / `docs/references.md` and that I did not re-open today.

## 0. Why the documentation prior collapses (the literature saw this coming)

- CASMI 2016 Category 3: the ChemSpider reference count **alone** put the right answer at rank 1 in
  143/208 challenges. The equal-weight combination of six in-silico fragmenters managed 82/208, and
  fragmenters + RT + refs reached 164/208 [CASMI2016, Table 5]. The organisers warn that this works
  only for well-known substances. Emerging or new substances "would have neither a high reference
  count nor a low database identifier", and the situation "is also likely to be drastically different
  for natural products and metabolites, where many more closely-related substances or even isomers
  could be expected" [CASMI2016].
- MetFrag 2.2: spectra-only gave 30 top-1 with PubChem. With reference and retention terms that rose to
  336/473 (71%) with PubChem and 420/473 (89%) with ChemSpider [MetFrag2.2]. The same benchmark design
  (library standards = well-documented compounds) is exactly why our validation reads 0.45 and the
  leaderboard 0.24.
- Takeaway: any class-2 validation built from molecules that *have* public spectra is biased toward
  well-documented compounds. The prior weight must be tuned on a low-documentation proxy (idea 1).

## 1. Top 5 actionable ideas (ranked by expected gain / effort)

| # | Idea | Expected gain | Effort | Evidence |
|---|------|---------------|--------|----------|
| 1 | **Low-documentation validation + analogue-support prior** (MetFusion / MS2Query / MARASON style) in place of the documentation prior | High | Low | [MetFusion] rank 28 -> 7; [MS2Query]; [MARASON] |
| 2 | **Test-set network consensus** (NAP-style rerank using spectral neighbours among the ~400 test molecules and confident class-1 hits) | Medium-high | Medium | [NAP] +29.0% rank-1 (Fusion), +19.8% (Consensus) vs MetFrag |
| 3 | **Forward-model rerank of same-formula shortlists** (ICEBERG / GLACIER MSG weights, fine-tuned on `enveda-180` timsTOF) | High | High | [ICEBERG2], [GLACIER] (prior review) |
| 4 | **Latent-taxon chemotaxonomic prior** from LOTUS, with the taxon inferred from the test set itself | Medium, uncertain | Medium | [TIS] Sirius 46.3% -> 71.6% rank-1, but with the *known* source organism |
| 5 | **NP-likeness / generative structural prior** (RDKit NP-score; chemical LM log-likelihood trained on COCONUT+LOTUS+train structures) | Low-medium | Low (NP-score) / Medium (CLM) | [NPscore], [NPrank2014], [DarkNPS], [DeepMet] |

### Idea 1. Fix the validation, then swap documentation for analogue support

**Validation.** Class-2 test compounds are, almost by definition, poorly documented. Rebuild the
class-2 holdout so it mimics that regime:
(a) hold out molecules whose PubChem substance and PubMed counts fall in the bottom quantiles;
(b) use `enveda-np-examples` (250 molecules, 1,184 spectra in `train.parquet`) as a second check;
(c) remove each held-out structure's own spectra from the library, as now.
Refit the fusion weights on (a)+(b). The documentation weight should shrink until val and LB agree.
This needs no new model.

**Analogue-support prior.** For candidate c and query q:
`S_analog(c) = sum over top-k library spectra j of sim(q, j) * Tanimoto(c, struct_j)`.
That is MetFusion's idea of fusing in-silico ranking with library-search hits on *similar*
compounds [MetFusion: median rank of the correct compound 28 -> 7 on 1,062 spectra]. MS2Query does
the analogue part with learned similarity (MS2DeepScore + Spec2Vec + precursor mass) [MS2Query].
MARASON pushes the same principle into a forward model through retrieval augmentation [MARASON].
Class 2 has no exact spectrum, but its analogues often do, and the 2.5M-spectrum training set (1.15M
`enveda-180` timsTOF spectra over 183k structures) is a dense analogue library in the right instrument
domain. A cheaper companion term is **chemical-space density**: the max or mean Tanimoto of c to the
`enveda-180` structure set. It says "looks like Enveda chemistry" without asking how often c is cited.

### Idea 2. Network consensus inside the test set

NAP reranks each node's in-silico candidates by structural agreement with its spectral-network
neighbours' candidates. Fusion scoring raised rank-1 by 29.0% and consensus scoring by 19.8% over
MetFrag alone [NAP]. Related variants:
- ConCISE propagates class-level consensus over subnetworks (>95% TPR at default 50/70/70% thresholds) [ConCISE].
- MolNetEnhancer adds ClassyFire and MS2LDA substructures [MolNetEnhancer].
- SNAP-MS annotates compound families from the *formula distribution* of a subnetwork, using Natural
  Products Atlas groupings and no reference spectra [SNAP-MS].
- ZODIAC reranks formulas over a network with Gibbs sampling and cut wrong formulas 16.5-fold on one
  plant dataset [ZODIAC].

Enveda's ~400 molecules come from one isolation platform [EnvedaPR], so related analogues (glycoside
series, adduct and CE variants) should cluster. Practical recipe: build a kNN graph over test
molecules (DreaMS or MS2DeepScore embeddings, or modified cosine). Add the confident class-1 hits as
anchored nodes. Then add `lambda * mean_Tanimoto(c, top-n candidates of neighbours)` to each
candidate's score. The public notebooks already do some of this. The gain over them comes from
anchoring on class-1 identifications and from formula-family (SNAP-MS) consistency.

### Idea 3. Forward models for the isomer problem

Documentation-free and spectrum-driven. On MassSpecGym, the forward-model rerankers are well ahead of
fingerprint retrieval: GLACIER 70.0, ICEBERG 2.0 64.0, FraGNNet 46.6 vs MIST 14.6 hit@1 on mass
candidates. On the isomer-only formula challenge, GLACIER reaches 49.9 hit@1 (prior review, from
[GLACIER]'s table). Use MSG-trained weights only (see Section 3). Fine-tuning on the `enveda-180`
timsTOF spectra is probably required for 10 adducts and the timsTOF CE scale. Apply only to a short
same-formula list from stage 1.

### Idea 4. Chemotaxonomic prior when the organism is unknown

Taxonomically Informed Scoring (TIS) adds a bonus inversely proportional to taxonomic distance
(family < genus < species match; a family match is worth 1.0 on a 0-1 normalised spectral score)
between the sample's source organism and the candidate's reported organisms. On 2,107 spectra rank-1
went from 214 to 1,510 (ISDB-DNP), 975 to 1,508 (Sirius) and 180 to 546 (MS-Finder) [TIS]. **Caveat:**
the benchmark used each standard's own documented source organism, which is optimistic. Our test has
no organism metadata (the `test.parquet` columns are spectra, adduct, instrument and CE only).

Adaptation: infer a *latent* taxon distribution P(family) from (i) LOTUS organisms of confident
class-1 identifications in the test set and (ii) LOTUS organisms of `enveda-np-examples` structures.
Then score `S_taxo(c) = sum over families f of P(f) * 1[c reported in f]` using the LOTUS
structure-organism pairs [LOTUS]. The frozen v11 dump (2026-04-13) is 20 MB, CC-BY-4.0. Even
without taxa, "c has any LOTUS or COCONUT occurrence" is a cheap NP-membership feature. It is not a
citation count, although it is still correlated with being described in the literature. `tima`
implements TIS plus network consistency in R and is useful as a reference implementation [tima].
Measure it on the low-documentation validation before trusting it.

### Idea 5. Biosynthetic-likeness priors

- **NP-likeness** (Ertl): a Bayesian fragment score on a -5..5 scale. It is in RDKit `Contrib/NP_Score`
  and was trained on ~50k NPs vs ~1M ZINC molecules [NPscore], [RDKitNP]. As a candidate-ranking
  prior it has only been tested for NMR-based CASE: the correct structure was rank 1 in 17/35 cases
  with NP-likeness vs 9/34 without [NPrank2014]. Cheap to compute, but expect a small effect inside
  same-formula sets, where most candidates already look NP-like.
- **Generative structural prior**: DarkNPS used the sampling frequency of a chemical LM trained on
  known compounds as a "structural prior", giving 51% top-1 and 86% top-10 for unseen designer drugs
  [DarkNPS]. DeepMet extends the idea to metabolites learned from known structures' "latent
  biosynthetic logic" [DeepMet]. For us, a CLM trained on COCONUT + LOTUS + training structures, with
  per-atom log-likelihood used as a prior feature, is the principled replacement for "documentation".
- **NPClassifier / CANOPUS** class consistency: predict pathway, superclass and class from the
  spectrum (CANOPUS, 2,497 classes) or from a fingerprint, and penalise candidates whose NPClassifier
  class disagrees [CANOPUS], [NPClassifier]. CANOPUS itself runs only inside SIRIUS (web service).

### Bolder structural changes (optional)

- **Drop PubChem documentation features entirely** for queries with no confident spectral hit. Use the
  pool order training structures ∪ COCONUT ∪ LOTUS first and PubChem same-formula second, with
  pool membership as a feature. That matches the public 710k-pool approach, plus a PubChem fallback.
- **Learn the prior, don't hand-craft it**: train a LambdaMART ranker on the low-documentation
  validation with features {fingerprint cosine, contrastive score, forward-model cosine, analogue
  support, network consensus, NP-score, CLM log-likelihood, LOTUS taxon score, pool membership,
  log docs}. Let the data set the weight on log docs.
- **Selective routing via confidence** (COSMIC-style): COSMIC scores CSI:FingerID hits with kernel
  density P-values plus an SVM and annotated 1,715 high-confidence structures absent from spectral
  libraries [COSMIC]. Use a similar confidence to decide per molecule whether class-1 library search,
  class-2 database ranking or class-3 generation fills the 25 slots.

## 2. Methods with references (by family)

### 2.1 Fingerprint prediction and how priors are combined
- **CSI:FingerID / SIRIUS** [CSI:FingerID]: fragmentation tree, kernel fingerprint prediction, then
  PubChem search. Won CASMI 2017 categories 1 (natural products), 2 and 4; in category 4 it identified
  66/198 (33.3%) [CASMI2017]. CSI:IOKR won CASMI 2016 Category 2 (41% challenge wins, >30% top-1) [CASMI2016].
  SIRIUS docs warn that with a PubChem-size database a low-information spectrum cannot pin down the
  structure [SIRIUSdocs]. SIRIUS 4 credits a company in Santa Clara, CA for training data. Whether
  that means NIST is **[UNVERIFIED]**.
- **MIST** [MIST]: subformula-set transformer. It beats the kernel method on fingerprint prediction
  for >70% of standards, and retrieval is equal or better for >66% (29% strictly better).
- Priors in this family are additive or rescaled terms: MetFrag combines fragmenter, references,
  RT and suspect-list membership [MetFrag2.2], and TIS adds a taxonomic bonus [TIS].

### 2.2 Contrastive spectrum-structure retrieval
- **JESTR** [JESTR]: joint embedding with CMC. Adding same-formula candidate negatives gave +11.4% rank@1.
  It beats pretrained SIRIUS by 31% and CFM-ID by 238% on MSG subsets.
- **MSAlign** [MSAlign]: frozen DreaMS (spectra) + MolDeBERTa (molecules), lightweight MLP projections,
  and a candidate-based contrastive loss. Code and splits released; NeurIPS 2026 poster. Exact MSG
  numbers were not in the abstract.
- **DreaMS** [DreaMS]: SSL on GeMS (GNPS spectra), with a 201M-spectrum DreaMS Atlas.
- **CLERMS** [CLERMS]: transformer spectrum embedder with InfoNCE+MSE (Anal. Chem. 2023). I did not
  find retrieval results.

### 2.3 Forward prediction
- **ICEBERG** v1 [ICEBERG]: Anal. Chem. 2024. **ICEBERG 2 / 2.1** and **GLACIER**, **MARASON**, **SCARF**
  are in the `ms-pred` repository [ms-pred]. Numbers on MSG are in Section 1, idea 3 (prior review).
  **CFM-ID** loses to JESTR by 238% on its MSG comparison [JESTR].

### 2.4 Taxonomic scoring
- **TIS** [TIS], **tima** [tima], **LOTUS** [LOTUS]: 750k+ referenced structure-organism pairs, on
  Wikidata. **COCONUT 2.0** [COCONUT2] stores organism, organism part and geography for NPs; data
  CC0, code MIT [COCONUTabout].

### 2.5 Networking and annotation propagation
- **NAP** [NAP], **MolNetEnhancer** [MolNetEnhancer], **ConCISE** [ConCISE], **SNAP-MS** [SNAP-MS],
  **ZODIAC** [ZODIAC], **MS2Query** [MS2Query]. MS2Query's preprint reports a 63% recall and a mean
  Tanimoto of 0.85 for analogues of molecules >600 Da. These numbers come from search snippets, so
  check them against the final paper.

### 2.6 NP-likeness and biosynthetic priors
- **NP-score** [NPscore], [RDKitNP]; **NP-likeness for candidate ranking** [NPrank2014];
  **DarkNPS** [DarkNPS]; **DeepMet** [DeepMet]; **NPClassifier** [NPClassifier]; **CANOPUS** [CANOPUS].

### 2.7 Candidate-set choice
- PubChem vs ChemSpider changes top-1 materially with the same scorer: 71% vs 89% with refs+RT in
  MetFrag 2.2 [MetFrag2.2]. Bigger pools hurt low-information spectra [SIRIUSdocs].
- **PubChemLite** [PubChemLite] is an exposomics subset (annotation-content tiers), built for MetFrag.
  It targets environmental chemicals, not NPs, so it fits poorly here, and it is a documentation
  filter in disguise.
- **COCONUT / LOTUS** are the natural NP pools. The public 710k pool (training structures + COCONUT)
  follows this logic. Recall for class 2 is bounded by pool coverage, so keep PubChem same-formula
  candidates as a second tier rather than dropping them.
- **Hypothetical-structure pools** (COSMIC's 28,630 combinatorial bile-acid conjugates) matter for
  class 3, not class 2 [COSMIC].

### 2.8 How CASMI winners ranked
- 2016: CSI:IOKR (Cat. 2, MS/MS only) and MS-FINDER (Cat. 3, 76% challenge wins, with metadata). The
  post-contest best was MetFrag+CFM+RT+Refs with 163/208 top-1 [CASMI2016]. Metadata (refs) dominated.
- 2017: CSI:FingerID won Cat. 1, 2 and 4 [CASMI2017].
- 2022: raw LC-MS/MS, 500 compounds, scored on adduct, formula, class and 2D structure. The results
  page returned HTTP 530. Search snippets show per-group 2D results such as 57/222 (26%) and 21/55
  (38%), but no winner or method write-up **[UNVERIFIED]** [CASMI2022].

### 2.9 What is known about the Enveda test molecules
- Enveda generated the test set "on the isolation and profiling platforms it built for drug
  discovery": about 400 molecules and about 2,500 spectra, none published. The molecules are "real or
  potential natural molecules and their analogs" [EnvedaPR]. Community READMEs say ~1,500 timsTOF
  spectra instead [CASMIsearch].
- Enveda's stated strategy is to build "a unique database of natural compounds, starting with plants".
  It runs a timsTOF Pro 2 on LC fractions of "complex samples collected from natural sources" [Bruker].
- MS2Mol / EnvedaDark: 226 NP spectra not in major databases [MS2Mol].
- **No public source names the taxa or species.** The official Kaggle page was not reachable (404 for
  the URL tried). Class proportions are **[UNVERIFIED]** here. The prior review states classes 2+3 are
  about 80%.
- Local evidence: `train.parquet` includes `enveda-180` (1,153,785 spectra, 182,941 InChIKey14,
  timsTOF) and `enveda-np-examples` (1,184 spectra, 250 molecules). The latter is the best available
  proxy for the test distribution and for inferring a latent taxon prior (idea 4).

## 3. Open code / weights and NIST status

| Tool | Code / licence | Weights | NIST status |
|---|---|---|---|
| MIST | MIT [MIST-gh] | `mist_fp_canopus_pretrain`, `mist_contrastive_canopus_pretrain` (Zenodo 8316682) | canopus_train = public GNPS data per README. The `csi2022` set includes NIST and is not redistributed. **Use only the canopus checkpoints.** |
| ICEBERG 2.x / GLACIER / MARASON / SCARF | MIT (`ms-pred`) [ms-pred] | MSG-trained ICEBERG and GLACIER on Dropbox | ICEBERG 2.1 ships a **NIST'23** model; NIST weights by request only, so **banned**. The ICEBERG atlas (predicted spectra for 91M PubChem structures) does not say which model produced it; treat it as NIST-derived and **do not use**. |
| JESTR | MIT [JESTR-gh] | NPLIB1 and MassSpecGym weights in repo | Released weights are public-data only (other datasets "under licensing agreements") |
| DreaMS | MIT [DreaMS-gh] | Zenodo 10997887, HF | Pre-training on GeMS (public GNPS). NIST use in fine-tuned heads **[UNVERIFIED]** |
| MS2Query | open source [MS2Query] | GNPS-trained models | Training library **[UNVERIFIED]** in this session (expected GNPS) |
| CSI:FingerID / CANOPUS / COSMIC | SIRIUS; web service | n/a | Training data provenance **[UNVERIFIED]**; not usable offline |
| tima | R package [tima] | n/a | no MS model |
| NP-score | RDKit Contrib (BSD) [RDKitNP] | bundled model | no MS data |
| LOTUS | Zenodo v11, **CC-BY-4.0** [LOTUS-zen] | data | n/a |
| COCONUT 2.0 | code MIT, data CC0 [COCONUTabout] | data | n/a |
| ESP | — | paper model trained on NIST20 (prior review) | **banned** weights |

## References

- [CASMI2016] Schymanski E.L., Ruttkies C., Krauss M., Brouard C., Kind T., Dührkop K., Allen F., Vaniya A., et al. Critical Assessment of Small Molecule Identification 2016: automated methods. J. Cheminform. 2017;9:22. https://doi.org/10.1186/s13321-017-0207-1 (PMC5368104)
- [CASMI2017] Böcker lab news, "CASMI 2017 results are out", 2017. https://bio.informatik.uni-jena.de/2017/11/casmi-2017-results-are-out
- [CASMI2022] Fiehn lab, CASMI 2022 results. https://fiehnlab.ucdavis.edu/casmi/casmi-2022-results (snippets only; HTTP 530)
- [MetFrag2.2] Ruttkies C., Schymanski E.L., Wolf S., Hollender J., Neumann S. MetFrag relaunched: incorporating strategies beyond in silico fragmentation. J. Cheminform. 2016;8:3. https://doi.org/10.1186/s13321-016-0115-9 (PMC4732001)
- [MetFusion] Gerlich M., Neumann S. MetFusion: integration of compound identification strategies. J. Mass Spectrom. 2013;48(3):291-298. https://doi.org/10.1002/jms.3123
- [CSI:FingerID] Dührkop K., Shen H., Meusel M., Rousu J., Böcker S. Searching molecular structure databases with tandem mass spectra using CSI:FingerID. PNAS 2015;112:12580. https://doi.org/10.1073/pnas.1509788112
- [SIRIUSdocs] SIRIUS documentation, prerequisites / spectral quality. https://boecker-lab.github.io/docs.sirius.github.io/prerequisites
- [MIST] Goldman S., Wohlwend J., Stražar M., Haroush G., Xavier R.J., Coley C.W. Annotating metabolite mass spectra with domain-inspired chemical formula transformers. Nat. Mach. Intell. 2023. https://www.nature.com/articles/s42256-023-00708-3 ; [MIST-gh] https://github.com/samgoldman97/mist (quickstart/00_download_models.sh)
- [COSMIC] Hoffmann M.A., Nothias L.-F., Ludwig M., Fleischauer M., Gentry E.C., Witting M., Dorrestein P.C., Dührkop K., Böcker S. High-confidence structural annotation of metabolites absent from spectral libraries. Nat. Biotechnol. 2022. https://doi.org/10.1038/s41587-021-01045-9 (PMC8926923)
- [JESTR] Kalia A., Chen Y.Z., Krishnan D., Hassoun S. JESTR: Joint Embedding Space Technique for Ranking candidate molecules for the annotation of untargeted metabolomics data. Bioinformatics 2025. https://doi.org/10.1093/bioinformatics/btaf354 (arXiv 2411.14464) ; [JESTR-gh] https://github.com/HassounLab/JESTR1
- [MSAlign] Krzakala P., Melo G., Lançon C., Laclau C., Flamary R., Thévenot E., d'Alché-Buc F. MSAlign: Aligning Molecule and Mass Spectra representations for Metabolite Identification. arXiv 2605.19752, 2026 (NeurIPS 2026 poster). https://arxiv.org/abs/2605.19752
- [DreaMS] Bushuiev R. et al. Self-supervised learning of molecular representations from millions of tandem mass spectra using DreaMS. Nat. Biotechnol. 2025. https://doi.org/10.1038/s41587-025-02663-3 ; [DreaMS-gh] https://github.com/pluskal-lab/DreaMS
- [CLERMS] Contrastive Learning-Based Embedder for the Representation of Tandem Mass Spectra (CLERMS). Anal. Chem. 2023. https://doi.org/10.1021/acs.analchem.3c00260 (authors not captured)
- [ICEBERG] Goldman S., Li J., Coley C.W. Generating Molecular Fragmentation Graphs with Autoregressive Neural Networks. Anal. Chem. 2024. https://doi.org/10.1021/acs.analchem.3c04654
- [ICEBERG2] Wang R., Manjrekar M., ..., Coley C.W. Neural Spectral Prediction for Structure Elucidation with Tandem Mass Spectrometry. bioRxiv 2025. https://www.biorxiv.org/content/10.1101/2025.05.28.656653
- [MARASON] Wang R., Wang R.-X., Manjrekar M., Coley C.W. Neural Graph Matching Improves Retrieval Augmented Generation in Molecular Machine Learning. ICML 2025. https://arxiv.org/abs/2502.17874
- [GLACIER] Wang R.-X., Wang R., Coley C.W. GLACIER: Rethinking Mass Spectrum Prediction as an Object Detection Problem. arXiv 2606.29161, 2026. https://arxiv.org/abs/2606.29161
- [ms-pred] coleygroup/ms-pred README (MIT). https://github.com/coleygroup/ms-pred
- [TIS] Rutz A., Dounoue-Kubo M., Ollivier S., Bisson J., Bagheri M., Saesong T., Ebrahimi S.N., Ingkaninan K., Wolfender J.-L., Allard P.-M. Taxonomically Informed Scoring Enhances Confidence in Natural Products Annotation. Front. Plant Sci. 2019;10:1329. https://doi.org/10.3389/fpls.2019.01329 (PMC6824209)
- [tima] Rutz A., Allard P.-M. tima: Taxonomically Informed Metabolite Annotation (R package, v2.13). https://taxonomicallyinformedannotation.r-universe.dev/tima
- [LOTUS] Rutz A., ..., Bisson J., ..., Allard P.-M. The LOTUS initiative for open knowledge management in natural products research. eLife 2022;11:e70780. https://doi.org/10.7554/eLife.70780 ; [LOTUS-zen] frozen dataset v11 (2026-04-13, CC-BY-4.0): https://zenodo.org/records/19360665
- [COCONUT2] Chandrasekhar V., Rajan K., Kanakam S.R.S., Sharma N., Weißenborn V., Schaub J., Steinbeck C. COCONUT 2.0: a comprehensive overhaul and curation of the collection of open natural products database. Nucleic Acids Res. 2025;53(D1):D634-D643. https://doi.org/10.1093/nar/gkae1063 ; [COCONUTabout] https://coconut.naturalproducts.net/about
- [NAP] da Silva R.R., Wang M., Nothias L.-F., van der Hooft J.J.J., ..., Lopes N.P., Dorrestein P.C. Propagating annotations of molecular networks using in silico fragmentation. PLoS Comput. Biol. 2018;14(4):e1006089. https://doi.org/10.1371/journal.pcbi.1006089 (PMC5927460)
- [MolNetEnhancer] Ernst M. et al. MolNetEnhancer: Enhanced Molecular Networks by Integrating Metabolome Mining and Annotation Tools. Metabolites 2019;9(7):144. https://doi.org/10.3390/metabo9070144
- [ConCISE] Quinlan Z.A. et al. ConCISE: Consensus Annotation Propagation of Ion Features in Untargeted Tandem Mass Spectrometry Combining Molecular Networking and In Silico Metabolite Structure Prediction. Metabolites 2022;12:1275. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9786801/
- [SNAP-MS] Morehouse N.J., Clark T.N., McMann E.J., van Santen J.A., Haeckl F.P.J., Gray C.A., Linington R.G. Annotation of natural product compound families using molecular networking topology and structural similarity fingerprinting. Nat. Commun. 2023;14:308. https://doi.org/10.1038/s41467-022-35734-z
- [ZODIAC] Ludwig M. et al. Database-independent molecular formula annotation using Gibbs sampling through ZODIAC. Nat. Mach. Intell. 2020;2:629-641. https://doi.org/10.1038/s42256-020-00234-6
- [MS2Query] de Jonge N.F., Louwen J.J.R., Chekmeneva E., Camuzeaux S., Vermeir F.J., Jansen R.S., Huber F., van der Hooft J.J.J. MS2Query: reliable and scalable MS2 mass spectra-based analogue search. Nat. Commun. 2023;14:1752. https://doi.org/10.1038/s41467-023-37446-4
- [CANOPUS] Dührkop K. et al. Systematic classification of unknown metabolites using high-resolution fragmentation mass spectra. Nat. Biotechnol. 2021;39:462-471. https://doi.org/10.1038/s41587-020-0740-8
- [NPClassifier] Kim et al. NPClassifier: A Deep Neural Network-Based Structural Classification Tool for Natural Products. J. Nat. Prod. 2021;84(11):2795-2807. https://doi.org/10.1021/acs.jnatprod.1c00399
- [NPscore] Ertl P., Roggo S., Schuffenhauer A. Natural product-likeness score and its application for prioritization of compound libraries. J. Chem. Inf. Model. 2008;48(1):68-74. https://doi.org/10.1021/ci700286x ; [RDKitNP] RDKit Contrib/NP_Score/npscorer.py https://sources.debian.org/src/rdkit/202503.1-5/Contrib/NP_Score/npscorer.py
- [NPrank2014] Jayaseelan K.V., Steinbeck C. Building blocks for automated elucidation of metabolites: natural product-likeness for candidate ranking. BMC Bioinformatics 2014;15:234. https://doi.org/10.1186/1471-2105-15-234
- [DarkNPS] Skinnider M.A. et al. A deep generative model enables automated structure elucidation of novel psychoactive substances. Nat. Mach. Intell. 2021;3:973-984. https://doi.org/10.1038/s42256-021-00407-x
- [DeepMet] Qiang H., ..., Skinnider M.A. Language model-guided anticipation and discovery of mammalian metabolites. Nature 2026 (preprint: bioRxiv 10.1101/2024.11.13.623458). https://www.biorxiv.org/content/10.1101/2024.11.13.623458
- [PubChemLite] Schymanski E.L., Kondić T., et al. PubChemLite for exposomics (MetFrag-ready PubChem subset). J. Cheminform. 2021. https://doi.org/10.1186/s13321-021-00489-0
- [EnvedaPR] Enveda press release, "Enveda Is Launching the Next AlphaFold Contest...", 15 Sep 2026 (read via mirror): https://signalnewstampa.com/press-releases/92162/ ; original: https://www.businesswire.com/news/home/20260915334355/en/
- [Bruker] Bruker customer insight: Enveda. https://www.bruker.com/en/landingpages/bdal/customer-insight-enveda.html
- [MS2Mol] MS2Mol: A transformer model for illuminating dark chemical space from mass spectra. ChemRxiv 2023. https://chemrxiv.org/engage/chemrxiv/article-details/6492507524989702c2b082fc (authors not captured)
- [CASMIsearch] Community READMEs, e.g. https://raw.githubusercontent.com/Clyde0513/CASMI-2026/master/README.md
