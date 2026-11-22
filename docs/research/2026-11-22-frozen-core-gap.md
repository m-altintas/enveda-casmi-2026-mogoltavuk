# The frozen 0.465 core: what it does that we do not

Date: 2026-11-22. Read-only analysis. Nothing was executed except base64 decoding and text extraction.

**Sources.**
- The frozen payload: `FROZEN_B64` in cell 10 of `casmi26-0-495-what-moved-the-board-60-arms`, SHA-256 `d1e757c2…`. It is decoded to `<scratchpad>/frozen/frozen_0495.ipynb` (59 cells), and "FCELL n" below refers to its cells.
- Engine 2's embedded source (`ENG_FILES` in FCELL 32: `casmi_engine.py`, `pv.py`, `pv_fp.py`, `eng_runner.py`), extracted to `<scratchpad>/frozen/eng/`.
- Gluzdov's two notebooks, cited as FS n (`casmi-26-from-spectra-to-structures`) and DB n (`casmi-26-the-data-behind-spectra-to-structures`).
- The E006 and v7c notebooks, which are the same code at earlier versions.

The frozen payload's metadata names its source: `dmitriigluzdov/casmi-26-from-spectra-to-structures` built on `canqiang/casmi26-e006…`. In content it is DB version 26, public 0.465.

**Evidence labels.**
- **[V]**: verified by reading the code.
- **[D]**: stated in the notebook's text or code comments (an author claim, often an LB number).
- **[I]**: my inference.

**What could not be verified.** Engine 1's source (`casmi/engine.py`, `v1engine.py`, `casmi/derive.py`) and the ICEBERG/GLACIER fusion code (`fuse.py`, `gl_fuse.py`) live in Kaggle datasets that are not in `ref/`. Their behaviour below comes from call sites and comments only.

Prior reports (notebooks-A/B/C, synthesis) already cover the post-core overlays (neural RRF, extlib, network, FR, P5). They are not repeated here.

---

## 1. The frozen core, stage by stage

### 1.0 Order of execution

| Step | Cell | What it produces |
|---|---|---|
| Engine 2 (subprocess) | FCELL 32 | `ENG[mid]` = top-40 SMILES and keys |
| PubChem-only channel (subprocess) | FCELL 34 | `PC[mid]` = top-25 out-of-pool proposals, their f·z and S |
| Engine 1 (main) | FCELL 36-39 | `BASE[mid]` = top-60 list, `lib_max` |
| ICEBERG / GLACIER scoring and proxies | FCELL 41 | `ICE_SCORES` and `GL_SCORES`; PubChem list reordered within formula |
| Gated PubChem merge | FCELL 43 | main list (25) |
| Two-engine RRF | FCELL 45 / 49 / 52 | fused top 40, re-ordered within formula, cut to 25 |
| Tail fill, metric dedup | FCELL 47-48 | 25 distinct identities |
| Engine-2 leader at rank 2 | FCELL 53 | final `submission.csv` |

### 1.1 Candidate sources

| Channel | Universe | Window | Per molecule | Evidence |
|---|---|---|---|---|
| Engine 1 | Pool of 710,701 structures: train structures plus COCONUT (`pool_meta.parquet`, with precomputed `pool_fp`, `pool_frag_*`) | ±10 ppm of the neutral mass (median over spectra), 30 ppm fallback | Everything in the window, plus analog-generated structures (6 parents, ≤150, `gen_n_analog=6, gen_max_total=150`). Top 60 distinct are kept (`TOPN=60`). | [V] FCELL 26, 39; [V] 0.495 cell 30 asserts the generator config |
| Engine 1 library | train.parquet spectra plus 751 MassBank/MoNA/GNPS/MSnLib spectra of 469 *training* structures | — | Reference spectra only, no new candidates | [V] FCELL 36 `_build_external_reference_cache` |
| PubChem-only channel | PubChem tier of 105,875,489 rows, plus a 36,303-row delta and 11,177 rows deposited after the snapshot | ±10 ppm, full window, no cap | Pass 1: partial f·z on the ECFP4 bits, top `PC_N1=5000`, ∪ the top `POP_UNION=200` by pop. Pass 2: full f·z. **Structures whose key is in the pool are dropped.** Top `K=25`. | [V] FCELL 34 `probe_one`, `_window_bundle` |
| Engine 2 | COCONUT (prvsiyan fingerprints), 98,433 ChEBI/LIPID MAPS, 385,760 PubChemLite, train structures (keys deduplicated) | ±10 ppm (`PPM_WIN`), 30 ppm fallback | Whole window, top 40 after the blend | [V] `casmi_engine.build_pool`, `eng_runner.py` |
| Tail fill | Fusion overflow, Engine 1 tail, Engine 2 list, PubChem list, DreaMS mass list | ±10 ppm | Only fills vacant slots up to 25 | [V] FCELL 48. [I] The DreaMS file (`dreams_np_mass.npy`) is not among the frozen datasets, so this fill is probably inactive. |

Key structural fact [V]: the PubChem channel is restricted to structures *outside* the pool. Candidates are therefore partitioned into "pool" (train ∪ COCONUT) and "PubChem-only" before any scoring, and the two parts reach the final list through different rules (§1.4).

### 1.2 Scoring signals

#### FPNet: the backbone shared by all three channels [V] (`pv_fp.py`; `probe_core2.molecule_logits` in FCELL 34)

**Architecture.** A transformer of 6 layers, d=512, 8 heads.
- Peak tokens: sinusoidal embedding of the exact m/z, a sinusoidal embedding of the neutral loss (prec − m/z), and intensity.
- Global token: sinusoidal precursor embedding, CE/100, polarity and log precursor, plus learned embeddings for 11 adducts and 5 instrument families.
- Head: [CLS ‖ mean-pool] → 2048 → `nbits`.

**Inputs.**
- Peaks up to prec + 1.5 Da, an intensity floor of 0.1%, at most 8 peaks per 50 Da window and 128 peaks in total.
- Intensity is √(I / Imax).
- At most 16 spectra per molecule.

**Target.** 6,930 selected bits out of Morgan r2 4096 + Morgan r3 4096 + RDKit path-6 2048 + MACCS (`casmi_engine.fp_and_mass`, `fp_bits.npy`).

**Molecule-level logits.** `z = 0.5·(mean of per-spectrum logits + mean of per-polarity merged-spectrum logits)`, averaged over the models in the bank. The PubChem channel scales by 1.5 so that A+B+fold0 equals A+B + 0.5·fold0 (FCELL 34 comment).

**Candidate score.** `f·z` is the sum of the predicted logits over the candidate's *on* bits. [I] Up to a candidate-independent constant, this is the Bernoulli log-likelihood of the candidate fingerprint under the predicted probabilities. Engine 2 also uses `f·z / sqrt(|f|)`.

**Checkpoints.**

| Checkpoint | Used in | Training |
|---|---|---|
| `fpnet_full1` | Engine 1 | All train folds, the np-examples panel included. [D] FS 83 |
| FPNet A+B | PubChem channel | The training code excludes the panel library; the exact rosters are not published. [D] DB 15 |
| fold-safe `fpnet_fold0` | PubChem channel | Without identity fold 0 and without the panel. [D] |
| prvsiyan `fp_*.pt` (single and merged) | Engine 2 | Not stated in the code read. [I] Same architecture. |

**How strong it is** [D]:
- On the panel, with the answer removed from the pool, FPNet alone ranks the PubChem 10 ppm window at MRR@25 0.512 (DB 15). The panel is in-sample for some components.
- In the pool window, FPNet A puts the answer at top 1 for 89% of training queries and 42% of panel queries; full1, trained on the panel, reaches 89% there (FS 85).

#### Engine 1 ranker [V for the call site only] (FCELL 37, 39)

- `V.run(spectra, target)` returns candidates C, base features X (`casmi.engine.FEATURES`) and family features F.
- The families are named in the FCELL 26 header: "derivation evidence / class-3 priors, fragmentation 2.0, analog-structure relations, DreamsFP views".
- The ranker is a pickled LightGBM model with 4 boosters (their predictions are averaged), "retrained on the v1-engine simulation sim1x".
- [I] The exact feature list cannot be seen. The ranker probably includes library similarity, FPNet f·z, fragment and analog features, as in Engine 2.
- `lib_max` (the best library similarity) comes out of the engine.

**Pool documentation re-rank** [V] (FCELL 39): the score is `z(ranker score) + 0.15·(lsid + lpmid)` over the top 60. Only pool rows are re-ranked. Generated rows keep their slots and form their own formula groups (`'|gen'`).

#### PubChem channel score [V] (FCELL 34 `V17_PATCH.probe_one`)

**Score:** `S = z(f·z) + 0.15·pop_PC`, where `pop_PC = lsid + lpmid + 0.5·[spectral-library depositor] + 1.0·[COCONUT/LOTUS/NPAtlas] + 0.5·lotus_log + 0.5·lsynonyms`.

**Notes:**
- The z-score is taken over the pass-2 shortlist.
- Documentation enters the shortlist *only* through the 200-row union. Everything else is shortlisted by spectral f·z.

#### Engine 2: two blended rankers, with no documentation features [V] (`casmi_engine.py`, `pv.py`)

**Library channel** (`molecule_channels`):
- Spectral entropy similarity with entropy weighting when S < 3 (`pv._clean`, `entropy_sim`). Tolerance 0.01 Da, ≤256 peaks, intensity floor 0.2%.
- Computed against every library row within ±10 ppm. The library's neutral mass comes from `molecular_formula`, not from the precursor.
- Per candidate: max and mean over the query spectra, a precursor-shifted variant (the reference shifted by Δprecursor, max of shifted and unshifted), and a log spectrum count.

**Analog channel:**
- Shifted entropy similarity against one representative spectrum per structure within ±200 Da. The representative prefers timsTOF, then the spectrum with the most peaks.
- Top `N_ANALOG` analogs (200 in this run): an all-polarity list and a per-polarity list.
- Candidate features (`rank_features`, `_analog_feats`):
  - `max Tanimoto·sim³` and `max Tanimoto·sim⁶`;
  - `Tanimoto·sim`, best Tanimoto, Tanimoto to the top analog, sim-weighted mean Tanimoto, and the top analog's similarity.

**FPNet features:**
- `z(f·z)`, its rank, the gap to the best, the normalised f·z, and an is-best flag.
- Cross features: library × (1 − FP rank), analog × (1 − FP rank), FP-rank agreement with the library leader and with the analog leader, and the correlation of library and FP orders.

**MetFrag-lite:**
- Fragments from 1-2 bond cuts (≤34 bonds), H shifts of ±2, and adduct-specific charge carriers.
- The explained share of √intensity at 0.01 Da, taken as the max and the mean over spectra.

**Mass block:** `ppm`, `|ppm|`, `|ppm + 1.5|`. This is a timsTOF offset term inside the ranker.

**Rankers:** HistGradientBoosting *classifiers*, depth 6, 500 iterations, lr 0.03, min leaf 80.
- "pv": 8 models (priors 0.30/0.60 × 4 seeds) on `rank_train.npz` with FP features.
- "ours": 4 models (W_A 0.35/0.55 × 2 seeds) on `sim_rank_rows_nofp.npz` without FP.
- Both training sets are **simulation rows labelled class-1-sim (the reference kept) vs class-2-sim (the reference removed)**. The prior sets the weight of each simulation.
- Blend: `0.88·(1 − rank_pv) + 0.12·(1 − rank_ours)`. No popularity enters Engine 2.

#### Forward models [V for the call sites; the fusion code is not visible] (FCELL 41, 45, 52)

**ICEBERG** scores the union of the Engine 1 top 60, the Engine 2 top 40 not in Engine 1, and the PubChem list when `lib_max < 0.9`. Molecules without a library match are processed first.

**GLACIER** scores the same input **restricted to [M+H]+ spectra**. The similarity is the mean entropy similarity over the covered spectra, with the prediction made at the CE bucket of the mean CE (`gl_ex_mean`).

**N1A_D proxies** for molecules without [M+H]+:
- An [M+NH4]+ spectrum is relabelled as [M+H]+ (M = prec − 18.0338, peaks ≥ M + H − 1.5 removed).
- An [M−H2O+H]+ spectrum is relabelled the same way (peaks ≥ prec − 1.5 removed).
- Stepped-CE spectra are predicted at every CE bucket and the predictions are merged.

**Where each is used:**
- `BASE_ICE = False`: no forward model is applied to the Engine 1 list ("b420 showed it costs 0.009").
- The PubChem list is re-ordered within formula by `z(f·z) + z(ICE) + z(GL)`. The gate keeps the original top f·z.
- Final pass (FCELL 52, E006): within each formula group of the fused top 40, the order is one of
  - `z(RRF score) + 1.0·z(GL)`; ICE joins only for N1 proxy molecules;
  - `+ 0.5·z(MetFrag-lite)` when neither model scored the molecule (FCELL 51, a peak explained only by a 2-cut fragment counts 0.6);
  - `+ 1.0·z(ICE)` when only ICE scored it.
- Slots are kept, so the order changes only *within a formula*.

### 1.3 Per-adduct and ionisation handling [V]

- **Neutral mass:** a 29-adduct table (`pv.ADDUCTS`, `chem.neutral_mass`). The target is the median over the molecule's spectra. Library rows use the mass computed from their formula.
- **FPNet:** adduct and instrument embeddings, CE and polarity inputs. Merged spectra are built per polarity, with the majority adduct as the tie-break.
- **Library:** adduct-shifted matching (reference shifted by Δprecursor).
- **MetFrag:** charge carriers per adduct (`CARRIERS`: Na/K/NH4/formate/Cl variants).
- **GLACIER:** [M+H]+ only, with NH4 and water-loss proxies. [M+Na]+, [M+K]+ and [M−2H2O+H]+ are never proxied; ICEBERG is the fallback.
- **Peak cut:** Engine 2 drops peaks above prec + 2 Da, FPNet above prec + 1.5 Da.

### 1.4 Combination rules [V] (FCELL 43, 45, 49, 52, 53)

1. **Library freeze.** If `lib_max ≥ 0.9`, the Engine 1 list is kept untouched and no PubChem candidate enters.
2. **Slot merge.** `rel = top PubChem f·z − best pool f·z`, both under the same A+B logits. If `rel > 600`, PubChem proposals take slots {2,4,6,8,10}; otherwise {4,8,12,16,20}. (DB 31 adds slot 24 from v20.)
3. **Rank-1 promotion.** The PubChem leader takes rank 1 if `(S > 6 and pop_PC ≥ 5)` or its own `rel > 150`.
4. **Metric-identity RRF.** One vote per identity per list: `1/(3 + r_main) + 0.6/(3 + r_eng2)`. The top 40 are kept.
5. **Same-formula forward re-order** of those 40 (§1.2), then the cut to 25. Tail fill only appends identities and never demotes one (`assert_monotone`).
6. **Rank-2 insert.** The Engine 2 leader goes to rank 2 unless it is already rank 1.

**Fixed constants:** ALPHA 0.6, KRR 3, slot thresholds 600/150, S > 6, pop ≥ 5, LIB_TAU 0.9, POP_LAM 0.15, ICE_LAM = GL_LAM = 1.

### 1.5 Multiple spectra per molecule [V]

| Signal | Aggregation over spectra |
|---|---|
| Neutral mass | median |
| FPNet logits | 0.5·(mean per spectrum + mean per-polarity merged); at most 16 spectra |
| Library similarity | max per reference structure, also mean; shifted max |
| Analogs | max per analog structure over spectra (all-polarity and per-polarity lists) |
| MetFrag-lite | max and mean over spectra; adduct-aware max |
| GLACIER | mean over [M+H]+ (or proxy) spectra |

---

## 2. Ablation evidence on the public LB

One public molecule is worth about 0.004-0.008 (DB 31 says 0.008).

### 2.1 Version ladder of the core (FS 126, DB 71) [D]

| Version | Change | LB | Δ |
|---|---|---|---|
| FS 13 | Engine 2-type two-ranker blend + PubChemLite (no documentation features) | 0.341 | — |
| FS 17 | v4g main engine + PubChem channel + ICEBERG | 0.366 | |
| FS 18 | + GLACIER | 0.373 | +0.007 |
| FS 19 | Deeper PubChem shortlist (1000 → 5000) + documentation prior | 0.386 | +0.013 |
| FS 21 | + Engine 2 RRF fusion | 0.401 | **+0.015** |
| FS 24 | GLACIER on [M+H]+ only | 0.406 | +0.005 |
| FS 31 | Fragment score where ICE is absent | 0.410 | +0.004 |
| FS 39 | Main-list order and fusion weights | 0.415 | +0.005 |
| FS 40 | GLACIER alone in the final re-order | 0.422 | +0.007 |
| FS 43 | E006: metric-identity fusion + ICE fallback | 0.440 | **+0.018** |
| FS 46 | MetFrag gap where neither forward model scores | 0.441 | +0.001 |
| FS 48 | Engine 2 leader at rank 2 | 0.443 | +0.002 |
| FS 49 | Promotion Δ > 150 (was 250) | 0.446 | +0.003 |
| FS 51 | Engine 2 trees at depth 7 | 0.450 | +0.004 |
| FS 52 | ChEBI/LIPID MAPS in Engine 2 | 0.451 | +0.001 |
| FS 55 | Enriched PubChem prior, fold-safe FPNet, PubChemLite, depth 6 | 0.455 | +0.004 |
| DB 13 | GLACIER proxies when no [M+H]+ | 0.456 | +0.001 |
| DB 16 | Proxies kept where ICE exists; joint ICE + proxy GLACIER | 0.464 | **+0.008** |
| DB 26 | Candidate-specific rank-1 promotion | 0.465 | +0.001 |

### 2.2 Single-factor statements inside the core [D]

| Component | Effect | Source |
|---|---|---|
| **PubChem-only candidates removed (features kept)** | **0.464 → 0.409 (−0.055)** | DB 31 |
| Pool documentation re-rank `z + 0.15·pop` | +0.010 | FCELL 38 |
| Documentation prior inside the PubChem channel | +0.004 | FCELL 33 |
| GLACIER restricted to [M+H]+ | +0.006 | FCELL 40, 41 (v27) |
| ICEBERG / GLACIER as separate terms | "ICE +0.013 / GL +0.006" | FCELL 43 |
| ICE + GL both in the final fusion vs GL alone | 0.402 vs 0.417 (ICE −0.015) | FCELL 45 (b420 vs b416) |
| ICEBERG on the base list | −0.009 | FCELL 41 (b420) |
| Rank-1 PubChem promotion | ≥ +0.024, estimated +0.037 (b416 0.417 vs base415 0.374; b415c 0.393) | FCELL 43 |
| Analog parents 6 → 20 | 0.464 → 0.456 | DB 31, DB 71 v17 |
| Five fold-safe FPNets instead of one | 0.464 → 0.464 | DB 31 |
| Own spectrum-structure re-order of the final lists | 0.465 → 0.459 | DB 71 v27 |
| Ahmed v4 line: v4b (FPNet A engine bank) / v3.6 (+ ICEBERG, gated PubChem) / v4l (ICE = GL = 1) / v4m (full1) | 0.354 / 0.358 / 0.380 / 0.378 | FCELL 26 header |
| On a 0.440 base: stepped-CE GLACIER / MSEntropy centroiding / per-adduct merged spectra in Engine 2 FP / JESTR RRF / CFM-ID-4 LOTUS re-order (w 0.25 / w 1.0) / MetFrag joined to ICE | 0.436 / 0.440 / 0.424 / 0.418 / 0.440 / 0.422 / 0.440 | FS 125 |
| canqiang PubChem join at pop weight 0 (from the 60 arms) | −0.035 | notebooks-A |

[I] **The documentation prior is worth only about +0.02-0.03 LB in the core** (+0.010 pool, +0.004 channel, part of the FS 19 step). On the in-sample panel it looked huge (0.512 → 0.951). This matches our own probes: documentation is worth +0.022 on the LB (0.317 vs 0.295 without it), and documentation-only ranking scores 0.110. **The core's 0.465 is mostly spectral and structural evidence, not documentation.**

---

## 3. Gap table

| Component | Frozen core | Ours | Estimated LB value | Evidence |
|---|---|---|---|---|
| Spectrum → fingerprint model | FPNet transformer (exact m/z + neutral-loss tokens, adduct/instrument/CE/polarity conditioning), 6,930 multi-fingerprint bits, ensembles (full1; A+B+fold0; prvsiyan pair) | MLP on 1 Da bins of the top 64 peaks; FP head → Tanimoto; contrastive embedding | Largest; all three channels depend on it | [V] `pv_fp.FPNet`; [D] FS 85 (42% top-1 on the panel); ours: 0.073-0.152 top-1 against PubChem candidates (peak-transformer report). Different windows: indicative only. |
| Candidate scoring rule | `f·z` = Σ logits over on-bits (≈ log-likelihood), plus its z-score and rank | Tanimoto of predicted vs candidate FP, plus embedding cosine | Medium; free to test | [V] `probe_one`, `rank_features`; [I] likelihood argument |
| Multi-spectrum FP aggregation | Mean of per-spectrum logits and per-polarity merged-spectrum logits | (unknown / per-spectrum) | Small-medium | [V] `molecule_logits` |
| Candidate partition | Pool (train ∪ COCONUT) ranked first; PubChem-only in 5 fixed slots; rank 1 only via the gate; no PubChem if lib ≥ 0.9 | One joint ranking over the PubChem window plus train | High: the PubChem-only channel is worth 0.055, so the pool alone gives 0.409 | [V] FCELL 43; [D] DB 31 |
| PubChem shortlist | Top 5000 by spectral f·z ∪ top 200 by documentation | Top 5000 by documentation | Low (our cap probe showed no effect) | [V] FCELL 34; our doc-reliance report |
| Extra structure catalogues | ChEBI/LIPID MAPS 98k, PubChemLite 386k (Engine 2) | none (PubChem tier only) | +0.001 to +0.004 | [D] FS 52, 55 |
| Second independent engine + RRF | Engine 2 (no documentation, simulation-trained) fused at 0.6, k=3, metric identity | single ranker | **+0.015 (FS 21), +0.018 (FS 43, with ICE fallback), +0.002 rank-2 insert** | [D] FS 126 |
| Library similarity | Entropy similarity at 0.01 Da, entropy weighting, precursor-shift variant, max and mean, formula-based reference mass, 751 external spectra | Binned cosine (cos, has_lib, max_cos) | Medium (class 1 and analog quality) | [V] `pv.py`, `molecule_channels`, FCELL 36 |
| Analog features | Shifted entropy similarity within ±200 Da, timsTOF-first representatives, top 200 analogs, Tanimoto·sim³ / sim⁶, per-polarity lists, FP × analog agreement | Binned cosine to train spectra, Tanimoto to top analogs | Medium | [V] `analog_search`, `_reps`, `rank_features` |
| Ranker training data | Class-1-sim vs class-2-sim simulation rows, prior weighted (0.30/0.60, 0.35/0.55), bagged HGB / LightGBM | LambdaRank on our holdout + np-examples splits | Medium; it decides how much documentation the ranker learns to use | [V] `fit_rankers`, `fit_pv_rankers` |
| Documentation prior | Additive `+0.15·pop` after spectral z; absent from Engine 2 | Ranker features carrying 92% of the gain | Core: about +0.02-0.03. Over-reliance costs us CV-to-LB transfer. | [D] §2.2; our probes |
| Forward model | GLACIER [M+H]+ within formula groups of the top 40, λ 1, NH4/H2O proxies, ICE fallback, MetFrag gap λ 0.5 | ICEBERG tried (+0.004 calibrated), not deployed; MetFrag-like top-50 rerank at w 0.3 | GLACIER path about +0.03 in total (FS 18, 24, 40; DB 16) | [D] §2.1 |
| Generated analog structures | 6 parents, ≤150 structures, keep their slots | none | Unknown; more parents hurt (−0.008) | [D] DB 31 |
| Mass-error prior | `ppm`, `|ppm|`, `|ppm + 1.5|` features (Engine 2) | `|ppm|` | Small (≤ +0.004) | [V] `blk_mass` |
| Rank-1 protection | Slot merge, gated promotion, rank-2 insert, library freeze | none explicit (ranker decides) | Part of the merge value | [V] FCELL 43, 53 |

---

## 4. Top 5 hypotheses for 0.317 vs 0.465

The frame: without documentation features, our pipeline scores 0.295 on the LB. The core without its documentation terms should sit near 0.43-0.44 [I]. Engine 2 *alone*, with no documentation at all, scored 0.341 (FS 13) [D]. **The gap is spectral and structural, not documentation.**

### H1. Our spectrum-to-structure score is much weaker than FPNet's f·z.

**Evidence:**
- FPNet is the only spectral model inside every channel.
- FPNet alone gives panel MRR 0.512 over a full PubChem window, and 42% top-1 on the panel in the pool window, with a checkpoint that excluded the panel [D].
- Our best spectral-only scores against PubChem candidates are MRR 0.14-0.25 and top-1 0.07-0.15 (peak-transformer report). The windows differ, so this comparison is indicative only.
- The core scores a candidate by the summed logits of its bits [V], a likelihood-type rule. We use Tanimoto, which ignores calibration and the bits that are off.
- Our peak transformer was trained contrastively. FPNet is trained with a multi-fingerprint BCE (6,930 bits from Morgan r2/r3, RDKit path and MACCS).

**Cheap test:**
1. From our existing FP head, compute `fz = Σ_{on bits} logit(p̂)` and its z-score and rank per molecule.
2. Measure the spectral-only MRR on the np_examples and holdout PubChem candidates against `tani`.
3. If it wins, retrain the ranker with it and submit once.
4. Second step: train an FPNet-style multi-bit BCE head on our peak transformer, with neutral-loss tokens and adduct/instrument/CE embeddings, and test it the same way.

### H2. List layout: the pool-first partition with gated PubChem slots.

**Evidence:**
- Removing PubChem-only candidates drops the core from 0.464 to 0.409 [D]. The pool (train ∪ COCONUT, plus Engine 2's catalogues) therefore carries most of the score, and PubChem-only structures get only 5 slots unless a strong gate fires [V].
- Rank-1 promotion alone was worth ≥ +0.024 [D].
- We rank the whole window jointly and learned the NP flags' weights from CV. That CV over-valued documentation threefold (0.31 CV vs 0.110 LB), and our "pool first hurts S2" CV result rests on the same biased population (holdout answers are train structures).

**Cheap test:** one LB submission, with no retraining and only a re-layout of our existing scores.
1. Put candidates whose key is in train ∪ COCONUT in a main list, ordered by our score.
2. Insert the best non-pool candidates at {4,8,12,16,20}, or at {2,4,6,8,10} when their spectral margin over the best pool candidate is large.
3. Promote one to rank 1 only under a strict spectral margin.
4. Freeze the list when the library cosine ≥ 0.9.

### H3. No second, independent engine fused by RRF.

**Evidence:**
- Engine 2 fusion: +0.015 (FS 21).
- Metric-identity fusion with ICE fallback: +0.018 (FS 43).
- Rank-2 insert: +0.002 (FS 48).
- In the 60 arms, fusion with the v4g/v4n engines: +0.03 (notebooks-A).
- Engine 2 has no documentation features and is trained on simulated novelty, so its errors are decorrelated from Engine 1's [V].

**Cheap test:**
1. Fuse our deployed ranker with our existing no-documentation ranker (`ranker_dualananodoc_all`, LB 0.295) by `1/(3+r1) + 0.6/(3+r2)` over metric identities, top 40.
2. Place the no-documentation leader at rank 2 unless it is already rank 1.
3. Submit once. No training is needed.

### H4. No same-formula forward-model re-order with GLACIER on [M+H]+.

**Evidence:**
- The GLACIER path adds +0.007 (FS 18), +0.005 ([M+H]+ only, FS 24), +0.007 (GLACIER alone in the final re-order, FS 40) and +0.008 (proxies, DB 16) [D].
- ICEBERG was harmful on the base list (−0.009) and in the joint final fusion (−0.015) [D]. Our +0.004 with ICEBERG is consistent with ICEBERG being the weaker of the two.
- The core applies the forward model only within formula groups of the fused top 40, keeping slots [V].

**Cheap test:**
1. Run GLACIER on [M+H]+ spectra only.
2. Re-order within formula groups of our top 40 by `z(score) + 1.0·z(GLACIER)`.
3. Add the NH4 and H2O→[M+H]+ proxies for molecules without [M+H]+.
4. Evaluate on np_examples (timsTOF) before submitting.
5. Check the checkpoint first (§5).

### H5. Weaker library and analog evidence, and a ranker not trained on simulated novelty.

**Evidence:**
- Engine 2 uses entropy similarity at 0.01 Da with a precursor-shift variant, formula-based reference masses, timsTOF-first analog representatives within ±200 Da, and Tanimoto·sim³ / sim⁶ propagation over the top 200 analogs, with FP × library and FP × analog agreement features [V].
- On these features alone it reaches 0.341 [D], against our 0.295 without documentation.
- Its rankers are trained on rows labelled "reference kept" vs "reference removed", prior-weighted [V]. This teaches them what to trust when no library match exists.
- Our binned cosine at 1 Da loses the mass defect and the adduct shift.

**Cheap test:**
1. Replace the binned cosine with entropy similarity at 0.01 Da, plus the shifted variant, in both the library and analog features.
2. Add `max Tanimoto·sim³`.
3. Retrain on our splits with class-1/class-2 simulated rows weighted about 0.3/0.7.
4. Compare on np_examples S2 and holdout S2, which are CPU-only.

**Lower priority:**
- The timsTOF `|ppm + 1.5|` feature: small.
- ChEBI/LIPID MAPS/PubChemLite catalogues: +0.001-0.004.
- Analog-generated candidates: unproven, and more parents hurt.

---

## 5. Licence and compliance flags for the recommendations

| Item | Status | Action |
|---|---|---|
| FPNet-style model (H1) | Retrain ourselves on train.parquet. Their checkpoints derive from competition data (CC BY-NC); A+B rosters are unknown. | Do not reuse their weights; our own training is clean |
| Entropy similarity, RRF, slot layout, MetFrag-lite (H2, H3, H5) | Methods only, re-implemented | Clean |
| GLACIER checkpoint (H4) | The ahmedberatozer package is "MassSpecGym msg_all" per notebooks-B (LICENSE-NOTICE). I did not re-verify it; ms-pred also has NIST20-trained checkpoints. | Check the MANIFEST and hashes against the ms-pred MassSpecGym release before use. Our ICEBERG already uses msg_all (MIT). |
| PubChem spectral-library depositor bonus | The depositor set includes the NIST Mass Spectrometry Data Center (FCELL 11) | Do not adopt this flag. If depositor flags are used, drop the NIST group. |
| 751 external reference spectra (knowledge table) | MassBank/MoNA/GNPS/MSnLib with per-record licences; NIST-derived records not checked | If we build our own, drop GNPS-NIST14-MATCHES and keep provenance |
| COCONUT / ChEBI / LIPID MAPS / PubChemLite | COCONUT CC0, ChEBI CC BY 4.0, LIPID MAPS CC BY 4.0 (sergiomalv copy), PubChemLite labelled CC0 by the copier. [I] Verify against the Zenodo record. | Download from the primary sources ourselves |
| NPAtlas flags | CC BY-NC | Allowed (NC), attribute |
| Engine 1 "class-3 priors", "DreamsFP" families and the rankers' training rows (`rank_train.npz`, `sim_rank_rows_nofp.npz`) | Unknown provenance; code not inspectable | Do not reuse; rebuild the ideas only |
