# Leaderboard submissions

| Date | Notebook (version) | Method | CV np S1 | CV holdout S1 | Public LB |
|---|---|---|---|---|---|
| 2026-11-02 | teammate | spectral library search (cosine, 10 ppm) | - | - | 0.145 |
| 2026-11-19 | casmi-library-search-probe (v1) | mass-filtered library search, binned cosine, fill by mass | 0.913 | 0.716 | 0.154 |

Probe reading: library search scores ~0 on novelty classes 2-3, so LB ≈ p(class 1) × S1 score
→ class 1 ≈ 0.154 / 0.91 ≈ 17% (≈ 21% using the holdout). ~80% of the test is class 2-3.
Public LB covers ~31% of the test (~124 molecules), so this estimate is coarse.
