# GLACIER within-formula reorder (open MassSpecGym weights)

Date: 2026-11-23. Branch `exp/glacier-formula`.

## Setup

- Model: GLACIER (ms-pred, MIT), official MassSpecGym simulation checkpoint from the ms-pred
  README link (`models/glacier_msg/best.ckpt`, 23 epochs, `[M+H]+` only, Orbitrap/QTOF). The
  checkpoint holds only tensors and an OrderedDict (pickle globals checked statically); it is read
  with `torch.load(weights_only=True)` into a freshly built `JointModel`.
- Candidates: top 40 of the out-of-fold ranker (S1 ∪ S2) on the 761 holdout molecules whose answer
  is not in MassSpecGym; only candidates sharing a formula with another candidate are scored
  (`iceberg_export.py --top 40 --exclude-msg --multi-formula`, 29,044 pairs).
- Coverage: 376 of the 761 molecules have an `[M+H]+` spectrum. 28,253 predictions in 13 min on a
  GTX 1650 Ti (35 per second, about 3x ICEBERG).
- Reorder: `casmi.forward.formula_reorder`, applied after the fragment rerank. Inside each formula
  group of the top 40, rows are ordered by z(score) + w·z(GLACIER cosine), and the group keeps its
  slots.

## Results (376 covered molecules, mix 0.2 S1 + 0.8 S2)

| Variant | Plain | Calibrated | Δ calibrated, 95% CI |
|---|---|---|---|
| deployed (ranker + fragment rerank) | 0.503 | 0.262 | – |
| + GLACIER cosine, w 0.3 | 0.514 | 0.267 | [-0.000, +0.011] |
| + GLACIER cosine, w 0.5 | 0.517 | 0.270 | [-0.001, +0.016] |
| + GLACIER cosine, w 1.0 (public setting) | 0.493 | 0.257 | [-0.020, +0.011] |
| oracle within-formula order | 0.707 | 0.395 | – |

The sqrt and max cosine variants behave the same way. Weights above 1 hurt.

## Reading

- The best weight gains about +0.008 calibrated on the covered half, or about +0.004 overall,
  which is under one public LB molecule. The weight was picked on the same molecules, so this is
  an upper estimate.
- The within-formula slot is large: a perfect isomer order would add +0.20 plain (+0.13
  calibrated). Off-the-shelf GLACIER recovers about 6% of that.
- The public notebooks report about +0.03 from their GLACIER path. Their base list is an RRF of
  two engines without a fragment rerank, so it likely leaves more within-formula disorder for
  GLACIER to fix.
- The lever is a stronger isomer discriminator on timsTOF data: GLACIER fine-tuned on enveda-180
  and all adducts (MAGMa labels, GPU training), or a model trained directly on within-formula
  negatives.
