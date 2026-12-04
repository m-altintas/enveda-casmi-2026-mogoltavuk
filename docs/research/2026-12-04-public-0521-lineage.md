# Public 0.520-0.526 lineage vs pub517 (2026-12-04)

Sources: `ref/nb_1204/*` (downloaded 2026-12-04). Code cells were decoded (b85+lzma packs) and diffed cell by cell
against `ref/notebooks/dennis6886__v11` and against our `build/kernel_pub517/pub517.ipynb`. **pub517 is byte-identical
to dennis v11** (36 code cells, same hashes). Kaggle downloads carry no outputs, so every score below comes from
markdown text or the title. Confidence: **M** = a submission is quoted (ref id or version table), **A** = the author's
own claim with no ref, **T** = title only (usually a target).

## 1. What the lineage changes relative to pub517

### Shared base change (every 0.520/0.521 notebook)
pub517 = v66ag (0.517) + dennis's last two cells: `apply_variant(..., 'vt_tail_restore', 4.0)` ("label-free
interventions") and a proof assert. The kozykappa lineage **drops both** and appends new cells after the VT x analog
agreement cell. v66ag itself scored 0.517 without `vt_tail_restore`, so that step is about neutral.

### Cell / knob catalogue
| Cell / knob | Where | What it does | Parameters | Claimed LB | Conf. |
|---|---|---|---|---|---|
| **Formula-consensus overlay** (dennis V5 "bounded shortlist rerankers", mode `formula_consensus`) | all 0.520+ | Top 25 re-sorted by `-ln(1+i) + 1.35 * (0.75*mass_fit + 0.50*formula_consensus + 1.10*docs)`. mass_fit = Gaussian on ppm (sigma 5 ppm) vs median neutral mass; consensus = 1/sqrt(1+i)-weighted formula share in the top 10; docs = 0.46 PubMed + 0.31 LOTUS + 0.13 PubChem substances + 0.10 source breadth (from `pool_*.npy` and `pubchemlite_annotations.parquet` in the popularity-prior dataset). A new leader is accepted only from ranks 2-4. No trained parts. | scale 1.35 | with ICE/GL: 0.517 -> 0.520 | M (alexchilton 59278264, banany V5) |
| **ICE+GL isomer fusion v2, guarded** (adityaraj0612 exp355, kozykappa hardening) | all 0.520+ | After the overlay. Same-formula groups in the top 25: ICEBERG 2.1 + GLACIER simulated-spectrum similarity fused into base `1/(i+1)` with `gl_fuse.rerank_multi`, lambdas 0.5/0.5, `min_covered 2`; rank 1 can move. Session guard (8.75 h), validated atomic write, fail closed. | `ICEGL_GL_POLICY` | see next row | |
| `ICEGL_GL_POLICY` **H1N1 -> AS355** | as355 (kozykappa / torrreeesss), 78-arms | H1N1: GLACIER gets only real [M+H]+ spectra, else [M+NH4]+/[M-H2O+H]+ relabelled as [M+H]+ proxies. AS355: GLACIER gets the same input as ICEBERG (exp355 original, [M+H]+ and [M+Na]+). | 'H1N1' -> 'AS355' | 0.520 -> **0.521** | M (alexchilton 59305127) |
| **AN2** (koushikrudra "LB 0.521 CASMI+ Overlay + GLI", xuchentao copy `casmi26-0521-an2`) | an2, banany V9, ozertuu 0.509 nb | Analog channel stays in `dump` mode; the dump now also stores the SMILES of the top 5 analogs. For molecules with `direct < 0.80` (no library match), the top analog (ranker pred >= -0.5, best half by pred) goes to **rank 2**, before ICE/GL, which then judges it against the leader. Rank 1 never replaced by AN2 itself. Also adds a loop cap (2700 s / 7.25 h) to the analog cell and a session guard to the overlay. | `AN2_DIRECT_TAU 0.80`, `AN2_MIN_PRED -0.5`, `AN2_TOP_SHARE 0.5`, `AN2_SLOT 2` | 0.520 (H1N1 base) -> 0.521 | A (banany cites koushikrudra: 0.521) |
| **FCLC** forward consensus leader correction (torrreeesss) | as355 torrreeesss version, panyizhou forks | Last cell. Promotes a same-formula candidate at rank 2-3 to rank 1 only if ICE and GL both rank it top of the group, each with gap >= `MIN_GAP` and >= 15 % relative, library_max < 0.75, no tautomer duplicates, all group members scored, and Engine 1's main list had it at rank 1 (`main_rank == 1` in `frozen_candidate_evidence.parquet`). Reads `_ice_out`/`_gl_out` globals; abstains on non-[0,1] scores. | `MIN_GAP 0.04`, `MIN_REL_GAP 0.15`, `LIB_MAX 0.75`, `MAX_RANK 3`, `REQUIRE_ENGINE1 True` | title 0.521 (= base) | T |
| FCLC min gap 0.02 (panyizhouhahaha) | fclc-min-gap-0-02 | Only `FCLC_MIN_GAP 0.04 -> 0.02`. | | title 0.521 | T |
| **APRIOR rank-1 unlock** (panyizhouhahaha) | aprior-rank1-unlock | Only `APRIOR_KEEP1 True -> False` in the config. APRIOR may then change rank 1 except for "protected" molecules (extlib apex promotions, library_max >= 0.90). | | title 0.521 | T. History: +0.004 on the 0.501 base, +0.001 on 0.498, +0.000 on 0.506 (alexchilton) |
| **NLC** neutral-loss consistency (adityaraj0612) | pub0525-nlc, apex526, banany V5 | Before the VT tier. Finds labile bonds on each candidate (O-glycoside, C-glycoside cross-ring, acyl ester, sulfate, phosphate), computes the losses, scores each candidate by its share of the diagnostic intensity; ranks 2-25 by `-ln(rank) + NLC_W*score`; rank 1 fixed (`NLC_RANK1 False`). | `NLC_W 1.0`, `MIN_LOSS 75`, `MIN_INT 0.02`, tol 4 mDa / 8 ppm | kozykappa V5 with NLC = 0.520 = without NLC | M for "neutral" (banany V5 0.520 vs as355 lineage 0.520 without NLC); "pub0525" title = T |
| **ICEGL35** (mohitnehete2005) | apex526 | ICE/GL cell with `[:25] -> [:35]` (no-op: lists are <= 25) and **rank 1 locked** after rerank (`[_top25[0]] + ...`). Net: ICE/GL only reorders ranks 2-25. | | | T |
| **FACS** forward-aware consensus scoring (mohitnehete2005) | apex526 | Last cell. z-scores of the v1 (`neural_public`) and v80 (`neural_ours`) scorers per molecule; `sdr = mean(z) - 0.10*|z_pub - z_ours|`. Adjacent-swap passes on ranks 2-25: swap only if both scorers prefer the lower item, gain `= dlog-rank + 0.20*dsdr + 0.20*analog_delta > 0.015`, max shift 3, never undo an ICE/GL move, skip if direct >= 0.80 or library >= 0.90. Rank 1 locked. | as listed | title "526+" | T, no evidence; ranks 2-25 are worth ~0.01 of the score in total |
| banany V6: ICE/GL lambdas x2 | explained | | 0.5 -> 1.0 | **0.504** (-0.016) | M |
| banany V8: analogs at ranks 3/5/7, last step | explained | Top 3 analogs for `direct < 0.80` inserted after ICE/GL. | | 0.520 (= base) | M |
| banany V7: analogs at 2/4/6 before overlay | explained | ICE/GL then saw 270 multi-isomer lists instead of 12, 16 rank-1 swaps | | not submitted | - |
| banany current code: `ICEGL_LAM_SCALE 0.5` + AS355 + AN2 + tail 3/5/7 | explained | the announced next probe | | none | - |
| Unified meta-reranker (matterhorn3838 "nextgen") | nextgen | 0.509-era stack (no analog, no vtpid) + own v80 bundle swap + z-sum of rank prior, neural 0.30, FR 0.35, ICE 0.45, GL 0.45, mass penalty, rank 1 free unless library >= 0.88 or extlib lock | | none | - |
| 0.520 "from peaks" (ccuuuuy), 0.509 dual-neural (ozertuu) | | v66ag original + public `ozertuu/casmi26-analog-channel` (the analog code v66ag read from a private dataset) + overlay + ICE/GL H1N1 (+ AN2 in the ozertuu notebook) | | titles | T |

Not found in any downloaded notebook: "dualfp", "nn attn". "SDR" appears only as the FACS consensus term
(adityaraj0612's older exp378 "0516-sdr" is in `ref/notebooks`, not in this lineage).

### Lineage graph
```
v66ag (0.517) -> dennis v8/v11 (pub517 = v11 + vt_tail_restore, 0.517)
  -> kozykappa 0.520: - interventions, + overlay + ICE/GL H1N1     [also a V5 with NLC: 0.520]
       -> kozykappa as355 0.521: GL policy AS355                    (alexchilton 78-arms = verbatim copy)
            -> torrreeesss as355: + FCLC (gap 0.04)                  -> panyizhou: gap 0.02 | APRIOR_KEEP1 False
       -> koushikrudra 0.521: + AN2 before ICE/GL (H1N1)            (xuchentao an2 copy)
  -> panyizhou pub0525-nlc: + NLC, H1N1 (attaches glacier/iceberg) -> mohitnehete apex526: + ICEGL rank-1 lock + FACS
```

## 2. The 78-arms notebook (alexchilton)
217 scored submissions; the scored code is kozykappa as355 unchanged (0.521, ref 59305127). Arms are one-knob
changes against a fixed base; delta = arm - base.

**Helped (> +0.002)**
| Arm | Base | Delta |
|---|---|---|
| extlib overlay TAU 0.85 -> 0.80 | ozertuu 0.478 | +0.006 |
| APRIOR `_AP_KEEP1` True -> False | goodpjw2008 E180X 0.501 | +0.004 |
| N-1c LAM 0.25 -> 0.35 | analyticaobscura 0.488 | +0.004 |
| romanrozen CUSTOM w_top 0.25 / w_mid 0.75 | 0.468 | +0.004 |
| Engine 2 GBM max_depth 6 -> 7 | ahmedberatozer rel150 0.446 | +0.004 (but -0.006 on v461, v465, flexonafft; 0 on easonyanyan) |

**Small gains (+0.001/+0.002)**: `_AP_KEEP1` False on 0.498 (+0.001); VT `kmax` 10 -> 1 (+0.001); romanrozen VARIANT V4
(+0.002); NEURAL_WEIGHT w025o1 (+0.001).

**Neutral (27 ties)**: VT `kmax` 1->2, `c1` 1.5->1.25; v80 in the VT at 0.15; APRIOR_KEEP1 on pablodiegoo v30;
APRIOR label-shift correction; spectral-entropy challenger; train-spectrum retrieval; extlib TAU 0.90 / 0.75;
K_PEAKS 4->3; LIB_TAU 0.95; POP_W/SPEC_W 0.10; N-1c edge TAU 0.5; V8 MASS->BASE; NP_PROMO_MARGIN; LIB_HIT_GATE;
w_top 0.15; romanrozen V3; FRAG_LAM 0.5; EXT_BONUS 0.05; fusion window 40->80; library shield; MetFrag-lite weight 0.8;
group fragment fallback; e2 max_depth on easonyanyan; w_mid on Parallax; plus page-level ties: NPX_LAM 0.35/0.50/0.70,
E180X 1.1, FORMULA hedge, NPF prior on ranks 2-25, tier fill [3,12].

**Hurt (42 arms; largest)**
| Arm | Delta |
|---|---|
| NEURAL_WEIGHT/offset w075o3 / w050o3 / w025o10 | -0.047 / -0.022 / -0.020 |
| canqiang PubChem join (+POP_LAM 0) | -0.035 |
| own FPNet / fe_A / fe_D retrains replacing the public weights (7 arms) | -0.007 to -0.024 |
| popwenman V8 MASS -> RR / BOTH | -0.021 / -0.020 |
| w_top 0.25 -> 0.35 | -0.020 |
| engine-1 gen_n_analog 6 -> 12 | -0.009 |
| canqiang ALPHA 0.85 / 0.4 | -0.008 / -0.009 |
| bgunshui w_ours 0.3/0.4/0.6 | -0.006 each |
| RRF_OFFSET 3->5, w_mid 0.875, rescue 3 | -0.004 to -0.006 |
| APRIOR absent-adduct term x0.5 | -0.004 |
| N-1c `_NNET_LOCK1` False (network may change rank 1) | -0.004 |
| N-1c LAM 0.50 / 0.40 | -0.004 / -0.002 |
| VT `c` 0.75 / 1.25 | -0.003 / -0.001 |
| `_AP_LAM` 0.5 -> 1.0 | -0.002 |
| Page-level: APRIOR intensity term, `_AP_N_TRAIN` 120k, APRIOR censoring, APRIOR v2, VT pool scaling (0.392-0.471), APRIOR odds in VT, VT fill [2,10] | -0.002 to -0.117 |

**Lessons it draws**
- Of 78 arms 5 gained > +0.002, max +0.006; 42 fell, max -0.047. Weight pushes on neural/rank-1 fusion are the big losers.
- The board moved by adopting *new signals* from public notebooks (analog channel, overlay + ICE/GL), not by tuning.
- The author tuned author defaults back to their peak repeatedly (VT `c` 1.0, `_AP_LAM` 0.5): published defaults are already LB-tuned.
- One molecule is ~0.004 (they use 125-130 public molecules); +-0.002 is noise. A knob won here can be lost on private; final picks should favour large movers.
- Verbatim copies can score differently: dennis's parent-spectrum page (0.515) scored 0.497 twice for them because stages are skipped by wall clock. Check the scoring log.
- Held-out panels are not a ruler for overlay thresholds (panel preferred TAU 0.85, board 0.80). The visible test overlaps train (369/400 at cosine >= 0.995), so commit-run counts cannot forecast.
- Their own rebuild of the V66AG analog channel on the 0.512 code (LightGBM ranker on 853 rows, 269,260-structure library) + VT x analog agreement scored 0.517, the same as V66AG.
- banany adds: order matters (overlay on exp356 0.514 -> 0.508); ICE/GL is a tie-breaker, not a judge (x2 lambdas -0.016); flooding ICE/GL with analogs breaks rank 1; rank 1 is ~0.46 of the score and ranks 3-25 ~0.01.

## 3. Inputs vs pub517
pub517 inputs = dennis v11 inputs. Every lineage notebook uses **the same 16 datasets + popwenman v80 kernel** as pub517.
The datasets named in the task are **not new**:

| Input | In pub517? | Provides | Training code public |
|---|---|---|---|
| popwenman/casmi26-scorer-train-v80 (kernel) | yes | v80 spectrum scorer (pub/ours dual neural) | yes, it is the training kernel |
| bgunshui/casmi26-scorer-v2-model | yes | scorer v2 | yes (public training notebook) |
| ishankarnick/casmi-scorer-x1full | yes | VT tier scorer | yes |
| sanpier/casmi-spectrum-model-v1 | yes | v1 scorer bundle | train.py / prepare.py in the dataset |
| samartalwar/...-massbankharmonized | yes | MassBank harmonized library for the extlib overlay | per-row provenance, NIST rows filtered at load |
| taeyangg4/casmi26-extlib-gnps-full | yes | GNPS extlib | rebuild public; NIST filtered |
| taeyangg4/casmi26-fr3to25-clean | yes | FRNet ranks 3-25 | `fr_train_clean_v1.py` |
| sanpier/catalogue-experiment-saner | yes (unused) | — | partial |

Actually new relative to pub517:
| Input | Used by | Provides | Prize note |
|---|---|---|---|
| ahmedberatozer/casmi26-glacier, -iceberg | pub0525-nlc, apex526, nextgen, 0.520-peaks, 0.509 | ICE/GL packages (pub517 already finds them through the v4g reproduction assets; the as355/an2 notebooks do not attach these) | ms-pred official weights, allowed |
| ozertuu/casmi26-analog-channel | 0.520-peaks, ozertuu 0.509 | public copy of the v66ag analog code + `analog_ranker3.txt` | same provenance problem as the embedded ranker: training data not public. We already replaced it with our own ranker |
| hukumjailer DreaMS-GINE / timsTOF-GLACIER / OOF meta-ranker kernels | separate line, not in the 0.52x stacks | fold-0 DreaMS v2 + GINE dual encoder, NP GLACIER fine-tune, LGBM meta-ranker on 1,000 NP OOF queries ("0 NIST") | training kernels public; not an LB line yet |

**Prize view of the new cells**: overlay, ICE/GL, NLC, AN2, FCLC, FACS, APRIOR unlock are all rule-based code that reads
existing inputs. No new trained artifact enters. Points to check: the overlay reads `pool_lsid/lpmid/lotus_refs/np/src_mask.npy`
and `pubchemlite_annotations.parquet` from `dmitriigluzdov/casmi26-pubchem-popularity-prior` (audit item "check scripts
cover all columns" still open); AN2/FACS use whatever analog ranker is loaded (ours in pub517p3).

## 4. Expected value ranking

### LB track (on pub517)
| # | Change | EV | Why |
|---|---|---|---|
| 1 | Replace dennis's `vt_tail_restore` + proof cells with **overlay + guarded ICE/GL, policy AS355** (= kozykappa as355 / alexchilton copy, no FCLC) | **+0.004 measured** (0.517 -> 0.521) | verbatim measured twice in the chain; cheapest step. Check that the scoring log shows ICE/GL `status written` (wall-clock skipping) |
| 2 | + **AN2** before ICE/GL (needs the 2-line SMILES dump change in the analog cell + the AN2 cell) | +0.000 to +0.004 | +0.001 measured on the H1N1 base; AN2 x AS355 untested publicly. Genuine recall gain (class-3 answers), so also a private hedge |
| 3 | `APRIOR_KEEP1 False` | -0.002 to +0.004 | big gain on older bases, zero on a later one; shielded rank-1 change; one submission tells |
| 4 | FCLC (gap 0.04) | ~0, small upside | very tight gates, touches few molecules; rank-1 moves only with ICE+GL+Engine 1 agreement. Gap 0.02 is the same bet, looser |
| 5 | NLC | ~0 public | measured neutral; ranks 2-25 only; private hedge for glycoside/ester isomers |
| 6 | Analog tail at 3/5/7 (banany V8) | ~0 public | measured neutral; private recall hedge |
| 7 | ICE/GL rank-1 lock + FACS (apex526) | negative to 0 | the lock removes the ICE/GL rank-1 swaps that produced part of the +0.003; FACS acts on ranks 2-25 only. "526" has no evidence |
| — | ICE/GL lambdas x2, nextgen meta-reranker | avoid | -0.016 measured; the meta-reranker is an unguarded rank-1 fusion of the same kind that lost 0.02-0.05 in the arms |

Suggested sequence: (a) as355 recipe on pub517 = expected 0.521; (b) + AN2; (c) + APRIOR_KEEP1 False; final picks
favour (a)+(b) for the private split.

### Prize track (pub517p3, our Engine 2 rows + our analog ranker, LB 0.509)
| # | Change | EV | Note |
|---|---|---|---|
| 1 | overlay + ICE/GL AS355 | +0.003 to +0.004 | code only, no new artifacts; ICE/GL weights allowed. Close the popularity-prior column audit for the overlay |
| 2 | AN2 with **our** analog ranker | 0 to +0.004 | the best fit for our own work. `AN2_MIN_PRED -0.5` and the top-half gate assume the v66ag ranker's score scale: recalibrate on our holdout (same share of eligible molecules) before submitting |
| 3 | APRIOR_KEEP1 False | as LB | APRIOR trains at runtime on train.parquet, clean |
| 4 | FCLC / NLC / tail | ~0 | clean, cheap hedges |
| — | FACS | ~0 | clean (v1 + v80), low value |

The 0.008 gap between pub517p3 (0.509) and pub517 (0.517) sits in the replaced Engine 2 rows and analog ranker; none
of these cells closes it, but the overlay + ICE/GL step should add the same ~+0.004 on either stack.
