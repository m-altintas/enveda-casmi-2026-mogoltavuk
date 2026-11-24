# Leaderboard submissions

| Date | Notebook (version) | Method | CV np S1 | CV holdout S1 | Public LB |
|---|---|---|---|---|---|
| 2026-11-02 | teammate | spectral library search (cosine, 10 ppm) | - | - | 0.145 |
| 2026-11-19 | casmi-library-search-probe (v1) | mass-filtered library search, binned cosine, fill by mass | 0.913 | 0.716 | 0.154 |
| 2026-11-20 | casmi-mogoltavuk-v2 | v2: PubChem candidates + LambdaRank (library cosine, documentation, mass error, NP flags, fp model) | - | - | 0.244 |
| 2026-11-20 | casmi-mogoltavuk-v2 | v3: v2 + library gate 0.9 | - | - | 0.243 |
| 2026-11-20 | casmi-mogoltavuk-v2 | v3: dual-head fp + embedding model, dual ranker, gate 0.9 | - | - | 0.261 |
| 2026-11-20 | casmi-mogoltavuk-v2 | v4: analog-support features, gate 0.9 (tag sub/2026-11-20-analog-support) | - | 0.739 | 0.298 |
| 2026-11-21 | casmi-mogoltavuk-probe (v1) | v4 with the library gate off (tag sub/2026-11-21-analog-gate-off) | - | 0.728 | 0.302 |
| 2026-11-21 | casmi-mogoltavuk-probe (v2) | gate off + fragment rerank, top 50, w 0.3 (tag sub/2026-11-21-fragment-rerank) | - | 0.737 | 0.317 |
| 2026-11-21 | casmi-mogoltavuk-probe2 (v1) | probe: documentation-only order (`CASMI_POP_ONLY=1`) | - | - | 0.110 |
| 2026-11-21 | casmi-mogoltavuk-probe (v3) | probe: ranker without lsid/lpmid/pop | - | - | 0.295 |
| 2026-11-21 | casmi-mogoltavuk-probe (v4) | probe: PubChem cap 20,000 | - | - | 0.317 |
| 2026-11-21 | casmi-mogoltavuk-probe (v5) | probe: pool-first layout, PubChem-only at slots 2,4,6,8,10 (tag sub/2026-11-21-pool-first); calibrated CV 0.287 | - | - | 0.284 |
| 2026-11-22 | casmi-mogoltavuk-probe (v6) | probe: fpdual_v2_e4 + its ranker (tag sub/2026-11-22-fpdual-v2e4); calibrated CV 0.317 | - | - | 0.305 |
| 2026-11-23 | casmi-mogoltavuk-probe (v7) | fragment rerank weight 0.6 (tag sub/2026-11-23-frag-w06) | - | - | 0.323 |
| 2026-11-23 | casmi-mogoltavuk-probe (v8) | probe: fpdual_iso_e4 (same-formula PubChem negatives, 5 epochs on RunPod) + its ranker, frag w 0.6 (tag sub/2026-11-23-fpdual-iso); calibrated CV 0.323 vs 0.316 | - | - | 0.323 |
| 2026-11-24 | casmi-mogoltavuk-probe (v9) | fpdual_mfp_e4 (multifp target) + 5-seed LightGBM ranker bag, frag w 0.6 (tag sub/2026-11-24-mfp-bag); calibrated CV 0.330 | - | - | 0.331 |
| 2026-11-24 | casmi-mogoltavuk-probe (v10) | probe: fpdual_mfpfo_e4 (3,000 simulation structures held out) + 5-seed ranker bag trained with ~2,000 simulated-novelty molecules, frag w 0.6 (tag sub/2026-11-24-sim-rows); calibrated CV 0.337 | - | - | 0.316 |
| 2026-11-24 | casmi-mogoltavuk-probe (v11) | probe: full fpdual_mfp_e4 at test time + the v10 simulation-row ranker bag, frag w 0.6 (tag sub/2026-11-24-sim-rows-full); calibrated CV 0.338 | - | - | 0.332 |

Probe reading: library search scores ~0 on novelty classes 2-3, so LB ≈ p(class 1) × S1 score
→ class 1 ≈ 0.154 / 0.91 ≈ 17% (≈ 21% using the holdout). ~80% of the test is class 2-3.
Public LB covers ~31% of the test (~124 molecules), so this estimate is coarse.
