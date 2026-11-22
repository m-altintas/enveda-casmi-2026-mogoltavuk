# Cheap tests from the frozen-core gap analysis

Date: 2026-11-22. Branch `exp/fpdual-v2e4` (on top of `exp/peak-transformer`). Hypotheses from
`docs/research/2026-11-22-frozen-core-gap.md`, tested on our own pipeline without new training.

## 1. Spectrum checkpoints on the test-like validation (`casmi.specval`)

MRR of the answer among the S2 PubChem candidates (np_examples: 245 molecules, holdout: 1,679),
spectral score only. `lsum` = sum of the mean fingerprint logits over the candidate's set bits
(the public FPNet rule; equal to the Bernoulli log-likelihood up to a constant).

| Checkpoint | np emb | np tani | np lsum | holdout emb | holdout tani | holdout lsum |
|---|---|---|---|---|---|---|
| fpdual_v1 (deployed) | 0.246 | 0.140 | 0.092 | 0.249 | 0.134 | 0.100 |
| fpdual_v2_e0 | 0.196 | 0.105 | 0.064 | 0.210 | 0.092 | 0.070 |
| fpdual_v2_e1 | 0.251 | 0.139 | 0.093 | 0.249 | 0.130 | 0.097 |
| fpdual_v2_e2 | 0.284 | 0.162 | 0.106 | 0.266 | 0.144 | 0.109 |
| fpdual_v2_e3 | 0.302 | 0.181 | 0.117 | 0.280 | 0.155 | 0.115 |
| **fpdual_v2_e4** | **0.308** | **0.187** | 0.119 | **0.279** | **0.157** | 0.118 |
| peakformer_smoke (1 epoch) | 0.211 | 0.095 | 0.062 | 0.246 | 0.098 | 0.070 |

- The deployed fpdual_v1 checkpoint was chosen by isomer top-1 (epoch 1). On the test-like metric
  the model keeps improving to the last epoch: fpdual_v2_e4 is +0.06 emb MRR on np_examples.
- The logit-sum rule is the weakest score for every model here (hypothesis H1 not supported for
  our models; FPNet's 6,930-bit head may behave differently).

## 2. Pipeline, calibrated CV (s1 0.2, beta 0.22, zero 0.16)

| System | Plain | Calibrated | Δ vs deployed, 95% CI |
|---|---|---|---|
| deployed (fpdual_v1 ranker + fragments) | 0.627 | 0.316 | – |
| fpdual_v2_e4 ranker + fragments | 0.628 | 0.317 | [-0.003, +0.005] |
| RRF with the doc-free ranker, w 0.2 | 0.626 | 0.3165 | [-0.000, +0.001] |
| RRF, w 0.4 | 0.623 | 0.316 | [-0.001, +0.002] |
| RRF, w 1.0 | 0.582 | 0.303 | [-0.017, -0.009] |
| pool-first, PubChem-only at 2,4,6,8,10 | 0.573 | 0.287 | [-0.033, -0.025] |
| pool-first, at 4,8,12,16,20 | 0.567 | 0.283 | [-0.039, -0.028] |
| pool strict (no PubChem slots) | 0.550 | 0.272 | [-0.051, -0.037] |

Pool = train-library structure or COCONUT. Share of CV answers in the pool: S1 0.958, S2 0.779.

- The better spectrum model does not move the ranker (the ranker leans on documentation).
- RRF with the doc-free ranker is neutral.
- Pool-first loses 0.03 on our CV, while the frozen core credits most of its score to the pool
  (pool alone 0.409 by its authors). Our CV cannot judge this: its answers are well documented,
  so PubChem-only candidates are rarely the "famous but wrong" ones that pool-first protects
  against on the test. Submitted as a leaderboard probe.

## 3. Leaderboard probe

| Submission | Change | Calibrated CV | Public LB |
|---|---|---|---|
| 58690859 | pool-first, slots 2,4,6,8,10 (`CASMI_LAYOUT=pool_first`) | 0.287 | **0.284** |
| 58692259 | fpdual_v2_e4 spectrum model + its ranker (`CASMI_FPMODEL`, `CASMI_RANKER`) | 0.317 | **0.305** |

The calibrated CV predicted the probe within 0.003 (third held-out probe it gets right after the
doc-free and fragment-free rankers). The pool effect of the frozen core does not carry over to
our ranker; the calibrated CV can be trusted for layout decisions. Branch kept, not merged.

fpdual_v2_e4 lost 0.012 against a calibrated prediction of +0.001 [-0.003, +0.005]: about
1.5 molecule swaps on the public set, at the edge of LB noise. Its +0.06 test-like spectral MRR
did not reach the board through the ranker. fpdual_v1 stays deployed. Lesson: spectral-only
gains need a ranker that actually uses them; a better spectrum model alone is not a submission.
