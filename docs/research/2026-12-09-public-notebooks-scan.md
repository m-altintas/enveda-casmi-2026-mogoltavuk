# Public notebooks 2026-12-04 to 12-09: the 0.522-0.531 lineage (2026-12-09)

Sources: `ref/nb_1209/*` (54 kernels pulled 2026-12-09 with metadata, chosen from 322 kernels run since 12-04 by
score order, vote order and title). Code cells were decoded (b85+lzma and b64+zlib packs; decoder
`/tmp/claude-1000/s/045396632933/scratchpad/decode_nb.py`) and diffed cell by cell against the nearest notebook we
already had (`ref/nb_1204`, `ref/notebooks`) or against each other. Kaggle downloads carry no outputs, so scores come
from markdown text or titles. Confidence: **M** = a submission is quoted (ref id or a version table with scores),
**A** = the author's claim, no ref, **T** = title only.

**Board (alexchilton, 12-07 09:31 UTC):** leader 0.575, gold line (24th) 0.541, 0.527 = rank 188 of 7,034. 213 teams
held 0.527 at that time, so the public 0.531 is now the crowd baseline.

## 1. Headline
- **Top public score with evidence: 0.531** (sanpier "Neural Rank-1 Swap", M). Nothing above 0.531 has evidence.
  The higher titles are experiment ids or copied names: swx7ppj "541" (T, an unguarded rank-1 swap), haomingyang /
  guiwuer "0536 dreams" (T, the guiwuer kz5xx numbers are run ids; haomingyang copied kz536 byte for byte),
  swx7ppj / guiwuer "535" NL-RRF (T, old 0.509 line), guiwuer "kz550" (T, = sanpier verbatim or a 0.509+0.508
  ensemble), mohitnehete "apex 530" (T).
- **0.521 -> 0.531 in six measured steps**, all code-only plus **one new model family**: jnliang's four neural
  scorers (V7 CrossPhys, V9, V10, V11), CC0, trained **only on competition `train.parquet`**, training code published
  12-08 (`jnliang/casmi26-scorers-training-code`). That makes the whole 0.531 stack prize-compatible as far as these
  additions go.

## 2. Cell / knob catalogue (new since 12-04)
| Step / cell | Notebook | What it changes vs the nearest older notebook | Knobs | LB | Conf. |
|---|---|---|---|---|---|
| **FUSE_KEEP1** (rank-1 lock in ICE/GL fusion) | jiyuhao1213 v214 / v215; mizeroluckygall "safe isomer fusion" (= v214) | ICE/GL `rerank_multi` runs on ranks 2-25 only (`[top25[0]] + rerank(rest)`, base `1/(i+2)`). v214: GL policy back to H1N1, lambdas 0.5. v215: AS355, lambdas 0.65/0.65 | `FUSE_KEEP1 True`, `FUSE_W_ICE/GL` | 0.521 -> **0.522** | M (alexchilton 59344256). v214 + AS355 = 0.522 (M) |
| fuse75 | panyizhouhahaha "0.521 fuse75 as355" | v215 + lambdas 0.75/0.75, ICE/GL budget 1500 -> 3000 s, FCLC | `FUSE_W 0.75`, `_fw_budget(3000)` | **0.523** | M (alexchilton 59396233) |
| NPX 0.38 / FCLC library gate open | panyizhouhahaha "0.523 ..." | fuse75 + `NPX_LAM 0.35 -> 0.38` / `FCLC_LIB_MAX 0.75 -> 1.01` | | title 0.523 | T |
| Pair23 | jaxa623 | swap ranks 2/3 if rank 3 has more LOTUS refs and a pairwise logistic on catalogue evidence agrees | | 0.522 on 0.521; +0.000 on the lock base | A / M (alexchilton C66 59380999) |
| **STRAT** ("rerank only where it helps") | omerfarukmerey 0.524 | on AN2 + AS355 merged base (0.521): snapshot `submission_pre_overlay.csv` before overlay; at the very end the *weak* group (library_max < 0.825, extlib left rank 1 alone, positive mode only; 270/400 visible) gets its snapshot list back, so overlay, AN2 and ICE/GL are undone there. No lock, lambdas 0.5 | `STRAT_GROUP 'weak'`, `STRAT_SNAPSHOT` | 0.521 -> **0.524** | M (alexchilton 59391221) |
| KEEP1 on top of STRAT | alexchilton C71 | | | 0.523 (-0.001) | M |
| **analog TOP_NEIGHBOURS 8 -> 12** | yunlong v111 | one constant in embedded `analog_core.py` | `MIN_SCORE 0.35`: +0.000; AN2 `_TOP_SHARE 1.0`: +0.000 | +0.001 on three bases (0.524 -> 0.525) | A (yunlong table) |
| **e160: six-scorer isomer fusion** | jnliang e160 (H1N1) / e159 (AS355) | The overlay, AN2 and ICE/GL cells are replaced by one cell 36: vanilla formula-consensus overlay (scale 1.35, `w_spec 0`, identical to the old overlay) -> AN2 (share 0.5, rank 2, before fusion) -> fusion of same-formula groups on ranks 2-25 with rank 1 locked (`rerank_multi`, `min_covered 2`). Weights: ICE+GL covered **ICE .25 GL .25 V10 .22 V9 .10 CP .10 V11 .08**; one simulator **.34 / V10 .26 V9 .14 CP .14 V11 .12**; ICE-blind (negative mode etc.) **V10 .48 V9 .22 CP .16 V11 .14**. V10 and V11 are 2-checkpoint blends (final + best-validation; V11 0.6/0.4). Keeps STRAT. ICE/GL budget `min(1500, 0.45*(left-360))` | GL policy H1N1 | 0.524 -> **0.526**; AS355 the same | M (alexchilton 59434010) / A for e159 |
| e160 + N12 | kozykappa 0.527, dennis "rank stability", alexchilton 79-arms, mizeroluckygall e160-nb12 | e160 + `TOP_NEIGHBOURS 12` | | **0.527** | M (alexchilton 59460879) |
| N16 | banany v22, kchuang "nb16 dose", kchuang e367 (on 0.531) | `TOP_NEIGHBOURS 16` | | 0.527 (= N12) | M (banany v22). e367 on 0.531: T |
| positive-mode weights toward neural | banany v23 | ICE .20 GL .20 V10 .26 V9 .12 CP .12 V11 .10 | | 0.527 (= base) | M |
| **Neural rank-1 swap (C2 arm a)** | sanpier 0.531 (+ verbatim copies ozertuu, sachchidanandadaki, mizeroluckygall six-model, guiwuer kz550-s531, dennis spectral-neighbour) | 0.527 + one line in cell 36 exporting `_C2_E160_STATE` (member scores) + one new last cell. On **ICE-blind lists** (neither ICE nor GL scored any member), a same-formula challenger in the final top 25 with another tautomer-canonical IK14 that **all four** neural scorers score above the leader; margin = min over the 4 scorers of z(c)-z(leader) (z over the final top 25). The **15 lists with the largest margin** swap ranks 1 and 2; lists with `library_max >= 0.825` skipped; any error or session > 8.8 h leaves the file byte-identical. Dry run in commits | `C2_CAP 15`, `C2_LIB_GUARD 0.825`, `C2_START_MAX_H 8.80` | 0.527 -> **0.531** | M (sanpier V1, receipt 59467051; banany v24) |
| swap arm b (also ICE-covered lists, ranked by fused margin, fused > 0) | banany v26 | | | 0.531 (= base) | M |
| swap arm c (undo a VT x analog rank-1 change when all 4 neural prefer the old leader) | banany v27 | | | 0.531 | M |
| `C2_CAP` 20 / `C2_LIB_GUARD` 0.70 | banany "0.531 explained" V1 / V2 | | | 0.531 / 0.531 | M |
| 3-of-4 agreement (`C2_AGREE_A 3`, margin = 3rd z gap) | banany "0.531 explained" V3 | | | pending | - |
| guard 0.95 | banany "0.522 explained" v28 | | | pending | - |
| cap 8 / cap 30 | listenj s2cap8, xinghe v162 | | | none | T |
| `MAX_QUERY_SPECTRA 6 -> 10` (analog channel searches from 10 spectra) | gaozheng123 mqs10 (on 0.531, plus a cell forcing `KAGGLE_IS_COMPETITION_RERUN=1` in the commit), davutkursun v15 (on 0.527) | | | pending | T |
| CUSTOM `w_top 0.25 -> 0.05` | abhirupdas10 "LB 0.531 Score Notebook" | config only, on 0.531; its own markdown says the score is unconfirmed | | none | T. History: w_top 0.35 was -0.020, 0.15 neutral |
| **E1 multispectrum adjudication** | swx7ppj "541" (on 0.527, no swap cell) | public-v1 neural scorer exports per-spectrum scores; for **every** list, group spectra by (polarity, adduct, 10 eV CE bin), median of score(rank2)-score(rank1) per group; swap ranks 1/2 if >= 2 valid groups and >= 2/3 of them favour rank 2. **No library guard, no cap** | `E1_MIN_GROUPS 2`, `E1_GROUP_WIN_FRAC 2/3` | title 541 | T. Unguarded neural rank-1 moves lost 0.02-0.05 in the arms |
| **DreaMS block-cosine reorder v4** | guiwuer kz532 (on 0.522), kz536 = haomingyang "0536" (on 0.524), adityaraj exp491/495, coder057 exp498, hanzala exp493, rahulkrttty (on 0.531) | DreaMS embedding -> adapter (n10705013 aligner) -> 768-d (6x128 blocks) cosine vs molecule vectors; whole list re-sorted by `1/(K+chain_rank) + W/(KC+cos_rank)` **including rank 1**; also unions up to TOPN new structures from a 10 ppm window of a 725k pool | `K 8, KC 5, W 0.6, TOPN 25, PPM 10`; exp498: W 0.8, TOPN 40 | titles "0536" | T |
| MetFrag-lite 2-bond rescorer | coder057 exp498, adityaraj exp495 | sid0sid `frag_rescore.py` on non-weak lists, rank 1 kept | `_FR_ALPHA 0.2` | none | T |
| De novo MS2 -> SMILES merge | adityaraj exp495 | aideesis DN v1 (410 MB transformer, 20 samples, 12 ppm), 2 inserts at rank 3 on weak lists | | none | T |
| R1R / AN2W | davutkursun v7-v10 | weak lists keep STRAT's rank 1 but the late stages' order below; up to 3-5 analogs below the leader | | pending | - |
| Spectral Parallax | romantamrazov (on 0.524) | weak molecules only: an analog / VT candidate simulated with ICE+GL against same-formula rivals, inserted at rank 2-5 if both prefer it | | 0.524 stacked with NPX 0.38 + budget 3000 + FCLC + SDR: 0.524 (no gain) | M (banany v18) |
| SDR / "apex 530" | hanzala exp449 family, mohitnehete apex530 | neural-scorer agreement nudges ranks 2-25 (= FACS family) | | 0.524 family, no gain | M (banany v18) / T |

### Lineage graph
```
kozykappa as355 (0.521, our pub521) ------------------------------+
  -> jiyuhao1213 v214: FUSE_KEEP1, H1N1 (0.522 M)                  |  koushikrudra AN2 (0.521)
       -> v215: AS355, lambdas 0.65; panyizhou fuse75: 0.75 + budget 3000 + FCLC (0.523 M)
       -> mizeroluckygall safe-isomer (= v214) -> guiwuer kz532 + DreaMS reorder (T)
  + AN2 ---------------------------------------------------------> omerfarukmerey STRAT (0.524 M)
       -> yunlong N12 (0.525 A); romantamrazov Parallax (0.524 family); guiwuer kz536 / haomingyang "0536" + DreaMS (T)
       -> jnliang e160: one cell = overlay + AN2 + 6-scorer KEEP1 fusion (H1N1), STRAT kept (0.526 M) [e159 AS355: 0.526 A]
            -> + N12: kozykappa / dennis / alexchilton (0.527 M)    [N16 0.527 M; neural-heavy weights 0.527 M]
                 -> swx7ppj + E1 adjudication ("541" T)
                 -> sanpier + neural rank-1 swap on ICE-blind lists (0.531 M)
                      -> arm b / arm c / cap 20 / guard 0.70: all 0.531 M
                      -> pending: 3-of-4, guard 0.95, MAX_QUERY_SPECTRA 10, cap 8/30, w_top 0.05, DreaMS/frag/DN stacks
```

### What the 0.531 notebook changes vs our pub521 (kozykappa as355)
1. Analog cell: AN2's SMILES dump + loop cap, and `TOP_NEIGHBOURS 12`.
2. New snapshot cell before the overlay (`submission_pre_overlay.csv`).
3. The overlay cell and the ICE/GL cell are replaced by jnliang's cell 36 (overlay -> AN2 -> six-scorer KEEP1 fusion, H1N1).
4. New `_weak_group` helper + STRAT cell.
5. One export line in cell 36 + the C2 swap cell (last).
6. Inputs: 16 -> 23 datasets: + ahmedberatozer glacier/iceberg + five jnliang scorer datasets. Same v80 kernel.

## 3. Measured lessons (alexchilton 231 submissions, banany 28 versions)
- The last 0.010 came from new signals and **where** they act, not from tuning: rank-1 lock (+0.001), STRAT (+0.003),
  four new scorers that also cover negative mode (+0.002), N12 (+0.001), and the guarded rank-1 swap (+0.004).
- Every one-knob tweak of the 0.527 / 0.531 code tied (N16, weights, swap cap, guard, arm b, arm c). The swap touches at
  most 15 of 400 lists, about one public molecule per tweak.
- Guards do not stack: KEEP1 on top of STRAT -0.001, the 1-2 lock +0.000, Pair23 on the lock +0.000.
- Verbatim copies can score lower when wall-clock guards skip stages (dennis 0.515 page -> 0.497 twice). The 0.531 run
  takes 6.5-8 h on the hidden test; the swap stops after 8.8 h.

## 4. Inputs and prize view
| Input | Used by | Provides | Prize note |
|---|---|---|---|
| jnliang/casmi26-scorer-v7-xinst, -v7-crossphys, -v9-fwdfrag, -v10-fwdfrag, -v11-isomercross | every 0.526+ notebook | 4 neural forward-fragmentation / isomer scorers (0.65M-21.3M params) | **CC0. Trained only on `train.parquet`** (2.44M spectra, 275,810 IK14); the pool_meta structures from the v4g assets are used only as hard-negative SMILES (V7 CrossPhys) and validation decoys; val split keys from the v80 manifest. Training code: `jnliang/casmi26-scorers-training-code` (12-08). The `final_*` checkpoints see 100% of train. Looks clean; verify that `train.parquet` itself holds no NIST rows (our earlier audits say so) |
| ahmedberatozer/casmi26-glacier, -iceberg | 0.526+ | ICE/GL packages | as before (ms-pred weights, allowed) |
| n10705013/casmi26-align-weights-1011 (CC BY 4.0) + **casmi26-align-train-inputs-1014 (licence "other", described as a "private internal reference dataset")** | DreaMS reorder notebooks | DreaMS checkpoint, adapter, 725k molecule vectors | **prize risk**: licence and provenance of the inputs dataset are unclear |
| aideesis/casmi26-dn-model-v1 (CC0) | exp495 | de novo transformer "trained on 1.39M CASMI26 spectra excluding enveda-180" | no public training code found; unclear |
| sid0sid/casmi26-v15-assets (CC0) | exp495 / exp498 | DreaMS-NP, Spec2FP v2/v3, frag_rescore.py, analog_ranker3 | claims NIST-free; analog_ranker3 has the same provenance issue as before |
| hukumjailer GLACIER-PosNeg fold 0 (training kernel) | none yet | GLACIER fine-tuned on all 10 adducts, both polarities (986k spectra, 5.3 h T4). Fold-0 isomer MRR vs random same-formula decoys: negative NP 0.597 -> 0.721, Na/K 0.572 -> 0.663, positive NP 0.755 -> 0.775 (epoch 0 -> best) | public code, train.parquet, "0 NIST". Would make ICE-blind lists GLACIER-visible |
| prvsiyan/coconut-casmi26-candidates (CC BY-NC-SA) | chuyenhocielts (own pipeline, 0.295 A) | | not relevant |

## 5. What is worth trying for us (5 days to 2026-12-14)

### LB track (now 0.521)
| # | Change | Expected | Effort | Note |
|---|---|---|---|---|
| 1 | **sanpier 0.531 verbatim** (or ozertuu's identical refactor) | **+0.010 measured** (many verbatim copies at 0.531) | low: copy, attach 23 datasets + v80 kernel, submit | Check the scoring log: `e160 ... "status": "applied"`, n_v10/v9/cp/v11 scored > 0, `[strat] applied`, `[c2a] swap written: fires N`. One slot. |
| 2 | Wait for the pending public arms rather than spend slots: 3-of-4 agreement (banany V3), guard 0.95 (v28), `MAX_QUERY_SPECTRA 10` (davutkursun v15, gaozheng mqs10) | 0 to +0.004 each | none until they land | Every tweak on this base so far tied; adopt one only if it shows >= +0.002 |
| 3 | Our own: extend the swap idea to the ICE-covered lists **with STRAT's weak group excluded**, or add GLACIER-PosNeg (or our own ICE/GL) so negative lists get a simulator vote | unknown, small | medium | arm b (covered lists) tied publicly. The D3 learned ranker lost on LB by double counting the same signals; the swap works because it needs 4/4 agreement, a cap and a library guard |
| - | E1 adjudication, DreaMS RRF reorder, w_top 0.05 | avoid | | unguarded rank-1 changes; DreaMS also has a licence question |

Final picks: 0.531 verbatim as the safe pick; a second pick only from a measured > 0.531 variant.

### Prize track (now 0.509 = pub517p3: our Engine 2 rows + our analog ranker)
| # | Change | Expected | Effort | Note |
|---|---|---|---|---|
| 1 | Port the late stages of 0.531 onto pub517p3: snapshot, cell 36 (overlay + AN2 + six-scorer KEEP1 fusion), weak group + STRAT, C2 swap | +0.007 to +0.010 (the same chain gave +0.010 on the LB stack) | medium: same cells, attach 7 datasets; check STRAT's weak-group inputs (`frozen_candidate_evidence.parquet`, `submission_pre_apex_extlib.csv`, `submission_pre_uniq.csv`) exist in p3 | All added parts are code or CC0 models trained on train.parquet with public code. This is the largest prize gain available in the time left |
| 2 | Recalibrate AN2 for **our** analog ranker (pred floor -0.5, top share 0.5 assume the v66ag ranker's scale) and set `TOP_NEIGHBOURS 12` in our analog channel | 0 to +0.002 | low | hold the share of eligible molecules fixed on our holdout |
| 3 | Write the prize note: jnliang scorers' provenance (training-code dataset, train-only data), and the pool_meta use as negatives | - | low | |
| - | DreaMS reorder, DN model, sid0sid assets | avoid | | provenance unclear |
