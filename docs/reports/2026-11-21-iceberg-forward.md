# ICEBERG forward-model rerank (open MassSpecGym weights)

Date: 2026-11-21. Branch `exp/iceberg-forward`.

## Setup

- Model: ICEBERG (ms-pred, MIT), open weights trained on MassSpecGym 1.5 (`msg_all`, MIT data,
  no NIST). Separate env `casmi-2026-iceberg` (torch 2.4.1 cu118, DGL 2.4.0 from the `dglteam`
  conda channel, RDKit 2025.03). `data.dgl.ai` no longer resolves to AWS and fails TLS; it was not
  used.
- The checkpoint declares support for `[M+H]+` and `[M+Na]+` only, and for Orbitrap and QTOF.
  Other adducts get no score; unknown instruments are mapped to QTOF (timsTOF is a QTOF).
- Leakage: 1,239 of the 2,000 holdout answers and 225 of the 250 np_examples answers are in
  MassSpecGym. Evaluation uses only the 761 holdout molecules whose answer is not in it, of which
  420 have a supported spectrum.
- Scoring (`scripts/iceberg_export.py`, `scripts/iceberg_score.py`): the top 20 candidates of
  each molecule (out-of-fold ranker, S1 and S2 union); one prediction per (candidate, adduct,
  collision energy, instrument); ppm-tolerance cosine with the measured spectrum
  (`casmi.forward`), averaged over the molecule's spectra. 20,197 predictions in 30 min on a
  GTX 1650 Ti (11 per second).
- Evaluation (`scripts/eval_iceberg.py`): deployed system (ranker + fragment rerank) followed by
  a top-20 rerank z(score) + w * z(ICEBERG cosine); plain and calibrated mix, paired bootstrap
  against w = 0.

## Results (420 leak-free molecules with a supported spectrum)

| Variant | Plain | Calibrated | Δ calibrated, 95% CI |
|---|---|---|---|
| deployed (fragment w 0.3) | 0.483 | 0.249 | – |
| + ICEBERG cosine, w 0.2 | 0.488 | 0.252 | [-0.001, +0.007] |
| + ICEBERG sqrt cosine, w 0.2 | 0.490 | 0.253 | [-0.000, +0.008] |
| + ICEBERG sqrt cosine, w 1.0 | 0.452 | 0.237 | [-0.023, -0.002] |

A joint grid over the fragment weight (0, 0.3, 0.5) and ICEBERG weight did not do better than
fragment 0.3 + ICEBERG 0.2.

## Diagnostics (S2, molecules whose answer is in the top 20)

| Order of the top 20 by | Answer MRR | Answer top-1 |
|---|---|---|
| deployed score | 0.675 | 0.526 |
| ICEBERG cosine alone | 0.333 | 0.169 |
| fragment score alone | 0.255 | 0.085 |

ICEBERG alone separates the answer better than the fragment score, and it is nearly
uncorrelated with the ranker score (median within-molecule Spearman 0.10). It still adds little,
because the ranker already puts the answer first in half the cases and ICEBERG is too noisy to
overturn those orders.

## Reading

- Gain of about +0.004 calibrated on the molecules it covers, CI touching zero. On the public LB
  (~124 molecules) that is under one molecule swap: not worth a submission.
- Likely limits: training domain (MassSpecGym is mostly Orbitrap; the test is timsTOF), only two
  adducts, and leakage forcing a small evaluation set.
- Retraining ICEBERG on the competition data (timsTOF enveda-180, all ten adducts) would address
  the domain and adduct gaps but is a large project (MAGMa fragment annotation, GPU training).
