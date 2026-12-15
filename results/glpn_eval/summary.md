# GLPN vs neural isomer scorers (leak-free, TimNP-CV-500 folds 0/1)

Molecules: 207 (classes: {'pos_MH': 185, 'neg_only': 11, 'pos_noMH': 11}); candidates/list median 25, min 1; lists < 2 dropped. `random` = expected MRR of a random order for the actual list sizes.

## MRR / top-1 (rows: scorer or fusion; n = molecules where the true candidate has a score)

| scorer | all (full) | neg_only (full) | pos_MH (full) | pos_noMH (full) | sim-neg view | sim-ICE-blind view (no [M+H]+) |
|---|---|---|---|---|---|---|
| v10 | 0.827 / 0.75 (n207) | 0.742 / 0.55 (n11) | 0.858 / 0.80 (n185) | 0.387 / 0.18 (n11) | 0.756 / 0.62 (n115) | 0.630 / 0.50 (n88) |
| v9 | 0.825 / 0.74 (n207) | 0.712 / 0.55 (n11) | 0.854 / 0.78 (n185) | 0.450 / 0.27 (n11) | 0.777 / 0.66 (n115) | 0.638 / 0.52 (n88) |
| cp | 0.758 / 0.65 (n207) | 0.700 / 0.45 (n11) | 0.778 / 0.68 (n185) | 0.474 / 0.27 (n11) | 0.697 / 0.56 (n115) | 0.628 / 0.49 (n88) |
| v11 | 0.734 / 0.62 (n207) | 0.556 / 0.27 (n11) | 0.763 / 0.66 (n185) | 0.436 / 0.27 (n11) | 0.673 / 0.53 (n115) | 0.579 / 0.42 (n88) |
| gl | 0.844 / 0.77 (n192) | - | 0.861 / 0.79 (n185) | 0.402 / 0.14 (n7) | - | 0.490 / 0.35 (n17) |
| glpn | 0.835 / 0.75 (n204) | 0.753 / 0.60 (n10) | 0.856 / 0.78 (n185) | 0.504 / 0.33 (n9) | 0.725 / 0.59 (n113) | 0.607 / 0.44 (n64) |
| v7g | 0.741 / 0.63 (n207) | 0.617 / 0.45 (n11) | 0.769 / 0.66 (n185) | 0.395 / 0.27 (n11) | - | - |
| neural4 | 0.826 / 0.74 (n207) | 0.730 / 0.55 (n11) | 0.851 / 0.78 (n185) | 0.495 / 0.27 (n11) | 0.790 / 0.69 (n115) | 0.699 / 0.58 (n88) |
| neural4+glpn0.15 | 0.840 / 0.77 (n207) | 0.712 / 0.55 (n11) | 0.866 / 0.81 (n185) | 0.535 / 0.27 (n11) | 0.787 / 0.68 (n115) | 0.708 / 0.58 (n88) |
| neural4+glpn0.25 | 0.847 / 0.77 (n207) | 0.727 / 0.55 (n11) | 0.870 / 0.81 (n185) | 0.581 / 0.36 (n11) | 0.799 / 0.70 (n115) | 0.717 / 0.59 (n88) |
| neural4+glpn0.35 | 0.845 / 0.77 (n207) | 0.727 / 0.55 (n11) | 0.869 / 0.81 (n185) | 0.566 / 0.36 (n11) | 0.787 / 0.68 (n115) | 0.700 / 0.57 (n88) |
| 6P_noICE(gl) | 0.851 / 0.77 (n207) | 0.730 / 0.55 (n11) | 0.882 / 0.82 (n185) | 0.444 / 0.18 (n11) | 0.791 / 0.69 (n115) | 0.715 / 0.61 (n88) |
| 6P_noICE(glpn) | 0.843 / 0.76 (n207) | 0.727 / 0.55 (n11) | 0.866 / 0.80 (n185) | 0.581 / 0.36 (n11) | 0.787 / 0.68 (n115) | 0.712 / 0.58 (n88) |
| 5P_gl(gl) | 0.851 / 0.77 (n207) | 0.730 / 0.55 (n11) | 0.882 / 0.82 (n185) | 0.452 / 0.18 (n11) | 0.794 / 0.70 (n115) | 0.724 / 0.62 (n88) |
| 5P_gl(glpn) | 0.845 / 0.77 (n207) | 0.727 / 0.55 (n11) | 0.865 / 0.80 (n185) | 0.625 / 0.45 (n11) | 0.788 / 0.68 (n115) | 0.717 / 0.59 (n88) |
| random | 0.219 (n207) | 0.331 (n11) | 0.214 (n185) | 0.187 (n11) | 0.245 (n115) | 0.204 (n88) |

## Paired bootstrap deltas (MRR, 95% CI, 2000 reps, molecule resampling)

| comparison | group | delta | CI | n |
|---|---|---|---|---|
| neural4+glpn0.15 - neural4 | all (full) | +0.0144 | [+0.0009, +0.0308] | 207 |
| neural4+glpn0.15 - neural4 | neg_only (full) | -0.0182 | [-0.0636, +0.0242] | 11 |
| neural4+glpn0.15 - neural4 | pos_MH (full) | +0.0148 | [-0.0002, +0.0312] | 185 |
| neural4+glpn0.15 - neural4 | pos_noMH (full) | +0.0405 | [+0.0000, +0.1055] | 11 |
| neural4+glpn0.15 - neural4 | sim-neg view | -0.0039 | [-0.0210, +0.0118] | 115 |
| neural4+glpn0.15 - neural4 | sim-ICE-blind view (no [M+H]+) | +0.0088 | [+0.0013, +0.0192] | 88 |
| neural4+glpn0.25 - neural4 | all (full) | +0.0208 | [+0.0045, +0.0396] | 207 |
| neural4+glpn0.25 - neural4 | neg_only (full) | -0.0030 | [-0.0606, +0.0818] | 11 |
| neural4+glpn0.25 - neural4 | pos_MH (full) | +0.0184 | [+0.0014, +0.0362] | 185 |
| neural4+glpn0.25 - neural4 | pos_noMH (full) | +0.0864 | [+0.0081, +0.1939] | 11 |
| neural4+glpn0.25 - neural4 | sim-neg view | +0.0081 | [-0.0146, +0.0324] | 115 |
| neural4+glpn0.25 - neural4 | sim-ICE-blind view (no [M+H]+) | +0.0181 | [+0.0042, +0.0356] | 88 |
| neural4+glpn0.35 - neural4 | all (full) | +0.0193 | [-0.0014, +0.0414] | 207 |
| neural4+glpn0.35 - neural4 | neg_only (full) | -0.0030 | [-0.0606, +0.0667] | 11 |
| neural4+glpn0.35 - neural4 | pos_MH (full) | +0.0175 | [-0.0041, +0.0407] | 185 |
| neural4+glpn0.35 - neural4 | pos_noMH (full) | +0.0712 | [+0.0008, +0.1715] | 11 |
| neural4+glpn0.35 - neural4 | sim-neg view | -0.0033 | [-0.0324, +0.0286] | 115 |
| neural4+glpn0.35 - neural4 | sim-ICE-blind view (no [M+H]+) | +0.0015 | [-0.0210, +0.0223] | 88 |
| 6P_noICE(glpn) - 6P_noICE(gl) | all (full) | -0.0077 | [-0.0294, +0.0141] | 207 |
| 6P_noICE(glpn) - 6P_noICE(gl) | pos_MH (full) | -0.0165 | [-0.0378, +0.0036] | 185 |
| 6P_noICE(glpn) - 6P_noICE(gl) | pos_noMH (full) | +0.1370 | [-0.0068, +0.3112] | 11 |
| 6P_noICE(glpn) - 6P_noICE(gl) | sim-ICE-blind view (no [M+H]+) | -0.0033 | [-0.0406, +0.0332] | 88 |
| 5P_gl(glpn) - 5P_gl(gl) | all (full) | -0.0056 | [-0.0302, +0.0173] | 207 |
| 5P_gl(glpn) - 5P_gl(gl) | pos_MH (full) | -0.0164 | [-0.0388, +0.0040] | 185 |
| 5P_gl(glpn) - 5P_gl(gl) | pos_noMH (full) | +0.1736 | [-0.0182, +0.4097] | 11 |
| 5P_gl(glpn) - 5P_gl(gl) | sim-ICE-blind view (no [M+H]+) | -0.0072 | [-0.0494, +0.0332] | 88 |
| glpn - gl | all (full) | -0.0063 | [-0.0377, +0.0245] | 192 |
| glpn - gl | pos_MH (full) | -0.0050 | [-0.0360, +0.0280] | 185 |
| glpn - gl | pos_noMH (full) | -0.0405 | [-0.2299, +0.1570] | 7 |
| glpn - gl | sim-ICE-blind view (no [M+H]+) | -0.0989 | [-0.2370, +0.0396] | 17 |

## GLPN top-1 agreement with neural4 top-1 (veto / confirmation signal)

| group | n4 right: GLPN agrees | n4 wrong: GLPN agrees | P(n4 right given agree) | P(n4 right given disagree) | GLPN right when n4 wrong |
|---|---|---|---|---|---|
| all (full) | 137/153 | 9/51 | 137/146 | 16/58 | 16/51 |
| neg_only (full) | 5/5 | 3/5 | 5/8 | 0/2 | 1/5 |
| pos_MH (full) | 130/145 | 5/40 | 130/135 | 15/50 | 14/40 |
| pos_noMH (full) | 2/3 | 1/6 | 2/3 | 1/6 | 1/6 |
| sim-neg view | 60/77 | 11/36 | 60/71 | 17/42 | 7/36 |
| sim-ICE-blind view (no [M+H]+) | 27/36 | 8/28 | 27/35 | 9/29 | 1/28 |

## Protocol notes
- Test set: TimNP-CV-500 ∩ identity folds 0/1 = 214 unique ik14 (the 115/126 in the brief counted duplicate structure rows): 100 fold0 + 114 fold1, 1309 timsTOF spectra. 7 lists with no same-formula decoy dropped -> 207.
- Decoys ("hard", replicating jnliang): same-formula pool_meta (abo-v2-pool; key = tautomer-canonical ik14, != true key), 255 drawn with rng(20261130), then Top-24 by the CV V7-G_XINST retrieval score (build_cv_v7g_top25_cache.py logic, 96-peak tensors built from raw spectra). No ±10 ppm other-formula fill, so 79/214 lists are shorter than 25 (median 25, mean 19.5).
- Neural: CV checkpoints only (V10/V9/V11 best_validation, CP best_validation on v7_g_xinst_best); single seed (kernel blends CV+final for V10/V11).
- GLPN: fold-matched model; train-script featurisation (ADDUCT_MAP, e180 electron fix, clean_target_peaks, forward+_assemble_spec_frag, entropy sim), mean over all spectra (eval in training used first 3). [2M+X] spectra unscored.
- Base GL: gl_fuse.run_gl (ref casmi26-glacier, RDKit 2025.03 site), e160 H1N1 items.
- Fusions: sum lam * _zscore_dict within the list; no base-ranker z term (lists have no upstream order), no rank-1 lock.
- Views: neg = negative spectra only; nomh = drop [M+H]+ spectra (simulated ICE-blind); v7g row valid in full view only.
