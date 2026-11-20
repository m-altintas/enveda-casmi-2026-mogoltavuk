# Library gate, fpdual_v2 epochs and ranker tuning

2026-11-21. Starting point: v4 (analog-support features, dual ranker, library gate 0.9), public
LB 0.298. Three questions: does turning the library gate off help on the leaderboard, does the
longer-trained dual model (fpdual_v2) beat fpdual_v1, and is the ranker under- or over-fitted.

All CV numbers are the holdout_2000_s0 two-fold CV (`scripts/cv_docweight.py`, rankers trained on
np_examples plus the other fold, analog features joined). Mix = 0.2 S1 + 0.8 S2. Paired
differences are per-molecule reciprocal ranks on S2 (n = 1,679 molecules with an answer in the
tier), 2,000 bootstrap resamples, 95% intervals.

## 1. Library gate off

The gate moves a molecule's best library match to rank 1 when its cosine is at least tau. With
the analog ranker, CV favoured no gate at all. Threshold sweep, unweighted training:

| tau | S1 | S2 | mix |
|---|---|---|---|
| 0.90 (v4) | 0.739 | 0.547 | 0.585 |
| 0.93 | 0.738 | 0.556 | 0.592 |
| 0.95 | 0.734 | 0.564 | 0.598 |
| 0.97 | 0.729 | 0.572 | 0.604 |
| 0.99 | 0.717 | 0.579 | 0.606 |
| off | 0.728 | 0.590 | 0.617 |

Mix rises monotonically as the gate loosens, and no intermediate threshold keeps the S1 benefit
without the S2 cost. Leaderboard: v4 with the gate off scored **0.302** (v4: 0.298). The
difference is small relative to the public set (about 124 molecules, so one molecule moving
from rank 1 to unranked changes the score by about 0.008), but it agrees with CV in direction.
Merged into `main`; tag `sub/2026-11-21-analog-gate-off`.

## 2. fpdual_v2 epochs and a v1 + v2 ensemble

fpdual_v2 is the dual-head model trained for 5 epochs with every checkpoint kept. Epochs 1 and 4
were scored; an ensemble averages the `tani` and `emb` scores of fpdual_v1 and fpdual_v2 epoch 4
(`scripts/average_candidate_scores.py`). Difference to fpdual_v1 on S2:

| model | training | gate | S2 diff | 95% CI |
|---|---|---|---|---|
| v2 e1 | unweighted | off | -0.005 | [-0.013, 0.003] |
| v2 e4 | unweighted | off | +0.000 | [-0.010, 0.010] |
| v2 e4 | doc-weighted | off | +0.009 | [-0.001, 0.019] |
| v1+v2e4 | unweighted | off | -0.002 | [-0.010, 0.007] |
| v1+v2e4 | doc-weighted | off | +0.007 | [-0.001, 0.017] |

No interval excludes zero, so no new submission was made (the plan was to submit only on a
clear CV win). The spectrum-model side looks saturated for the current ranker: a longer-trained
model and a two-model average both land within noise of fpdual_v1. The doc-weighted rows lean
positive but the deployed ranker is trained unweighted, where unweighted training scores higher
overall (S2 0.590 vs 0.565 for fpdual_v1). Branches `exp/fpdual-v2`, `exp/fpdual-v2-ensemble`,
kept unmerged.

## 3. Ranker tuning

Grid over LightGBM rounds and num_leaves (deployed: 300 rounds, 31 leaves), unweighted, gate off.
S2 difference is against the deployed setting.

| rounds | leaves | S1 | S2 | mix | S2 diff | 95% CI |
|---|---|---|---|---|---|---|
| 150 | 15 | 0.711 | 0.595 | 0.618 | +0.006 | [-0.002, 0.014] |
| 150 | 31 | 0.720 | 0.596 | 0.621 | +0.007 | [+0.001, 0.013] |
| 150 | 63 | 0.733 | 0.583 | 0.613 | -0.008 | [-0.015, -0.001] |
| 300 | 15 | 0.709 | 0.593 | 0.617 | +0.004 | [-0.003, 0.012] |
| **300** | **31** | 0.728 | 0.590 | 0.617 | 0 | - |
| 300 | 63 | 0.734 | 0.578 | 0.609 | -0.014 | [-0.021, -0.007] |
| 600 | 15 | 0.714 | 0.580 | 0.607 | -0.012 | [-0.019, -0.005] |
| 600 | 31 | 0.729 | 0.581 | 0.611 | -0.011 | [-0.016, -0.005] |
| 600 | 63 | 0.737 | 0.578 | 0.610 | -0.014 | [-0.022, -0.007] |

More rounds and more leaves cost S2 consistently, so the deployed ranker sits at or slightly past
its best capacity. The one setting above the deployed one (150 rounds, 31 leaves: mix +0.003) is
one of nine comparisons with an interval that barely clears zero, and the cross-split check does
not confirm it:

| ranker | np -> holdout mix | holdout -> np mix |
|---|---|---|
| 300 rounds | 0.500 | 0.883 |
| 150 rounds | 0.496 | 0.895 |

Treated as no change. Branch `exp/ranker-tuning`, kept unmerged; it adds `--leaves` and
`--unweighted-only` to the CV script.

## 4. Not done: missing COCONUT structures

The 14,644 COCONUT-only structures missing from the PubChem tier (candidate-pool report, section
2) were profiled before building a supplementary tier part: 95% have no PubChem CID, so no
documentation (lsid = lpmid = 0). The ranker relies heavily on documentation, so these would
rank near the bottom of their windows, and the expected gain falls below the earlier 0.01
bound. CV cannot measure it (CV answers are training structures). Not built.

## Conclusions

- Gate off is the new default (LB 0.302, merged).
- The spectrum model, the ensemble and the ranker capacity are all within noise of the current
  setup. Further gains are unlikely to come from tuning these components; the remaining gap to
  the public 0.44-0.50 notebooks points at new signal (the candidate-pool report lists ICEBERG-style
  fragmentation scoring, a neural spectrum scorer and a GNPS overlay).

## Leaderboard

| submission | public LB |
|---|---|
| v4 analog support, gate 0.9 | 0.298 |
| v4, gate off (probe) | 0.302 |
