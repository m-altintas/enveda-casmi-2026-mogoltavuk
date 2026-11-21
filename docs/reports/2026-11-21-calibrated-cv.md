# Leaderboard-calibrated CV

Date: 2026-11-21. Branch `exp/calibrated-cv`. Follows `2026-11-21-doc-reliance-probes.md`.

## Method

`casmi.calibration` reweights the 2,000 holdout molecules so that CV scores match public-LB probes.

- Each molecule gets the weight exp(-beta * x). Here x = -log(documentation rank of the answer
  inside its 10 ppm PubChem window). Answers outside the window get the lowest x.
- A share `zero_share` of the test is assumed unreachable (class 3).
- Test MRR is predicted as (1 - zero_share) * weighted mean of 0.2 * RR_S1 + 0.8 * RR_S2.
- beta and zero_share are fitted by grid search on two probes: documentation-only (LB 0.110) and
  the current system (LB 0.317).
- Two other probes are held out to test the calibration: the ranker without the fragment stage
  (LB 0.302) and the doc-free ranker with the fragment stage (LB 0.295).

Per-molecule RR come from out-of-fold ranker scores (`cv_docweight.py --dump`) plus the deployed
fragment rerank (`casmi.fragments.rerank`). Script: `scripts/calibrate_cv.py`; fit in
`results/calibration.json`.

## Fit (s1_share 0.2)

beta = 0.22, zero_share = 0.16, effective sample size 1,108 of 2,000.

| System | Plain CV | Calibrated CV | Public LB |
|---|---|---|---|
| documentation only (fitted) | 0.314 | 0.110 | 0.110 |
| ranker + fragments (fitted) | 0.627 | 0.316 | 0.317 |
| ranker, no fragments (held out) | 0.617 | **0.309** | 0.302 |
| doc-free ranker + fragments (held out) | 0.510 | **0.274** | 0.295 |

What the held-out probes say:
- **Value of documentation features.** Plain CV +0.117, calibrated +0.042, LB +0.022.
- **Value of the fragment stage.** Plain +0.010, calibrated +0.007, LB +0.015.

The calibrated CV is much closer to the board than the plain CV. It still over-values
documentation by about 0.02, which is within two or three molecule swaps on the ~124-molecule
public LB. beta is stable across s1_share 0.1–0.3. zero_share is not identified: it moves between
0.035 and 0.205 depending on s1_share and on which probes are fitted, because it trades off
against beta. Do not read it as a class-3 estimate.

## Ranker trained on the calibration weights

Same OOF protocol. Training molecules weighted by the tilt with beta (`--calib-beta`), evaluated on
the calibrated CV (paired bootstrap against the current system):

| Training beta | Calibrated CV | Δ vs current | 95% CI |
|---|---|---|---|
| 0 (current) | 0.316 | – | – |
| 0.22 | 0.317 | +0.001 | [-0.003, 0.004] |
| 0.5 | 0.319 | +0.003 | [-0.000, 0.007] |
| 1.0 | 0.310 | -0.006 | [-0.010, -0.001] |

Reweighting the training set does not move the score: the ranker already makes what it can of
its spectral features. Not worth a submission.

## How to use it

- Report the calibrated CV next to the plain CV for every change (`calibrate_cv.py --extra
  NAME=OOFTAG[:FRAGFILE]`). Decide on the calibrated number and its paired CI against `full`.
- Treat documentation-heavy gains with suspicion: the calibrated CV still over-values them.
- Refit after every new LB probe (add it to `LB` in the script). More probes make the fit sturdier.

## Implication

The levers are better spectral evidence (stronger fingerprint/embedding model, forward model) and
class-3 coverage, not ranker training or documentation features.
