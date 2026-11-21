# Peak transformer spectrum encoder (exact m/z)

Date: 2026-11-22. Branch `exp/peak-transformer`. Not merged.

## Idea

fpdual_v1 bins peaks at 1 Da and loses the mass defect. `casmi.peakformer.PeakTransformer`
encodes each of the top 64 peaks as a token from Fourier features of its exact m/z and neutral
loss (wavelengths 0.01 to 2,000 Da) plus intensity, with a precursor token (neutral mass, adduct).
4 layers, width 256, 3.8M parameters. Same heads, losses, structure encoder and data rules as
fpdual_v1 (`train_contrastive.py --arch transformer`). One epoch, batch 512, 2.7 h on the
GTX 1650 Ti.

## Results

Validation of the training script (2% of training structures held out by key, top-1 of the true
structure against about 88 same-mass training structures):

| | fpdual_v1, epoch 1 | fpdual_v1, best | peakformer, epoch 1 |
|---|---|---|---|
| embedding top-1 | 0.503 | 0.511 | **0.553** |
| fingerprint Tanimoto top-1 | 0.267 | 0.333 | 0.303 |

Pipeline (ranker + fragment rerank, holdout two-fold OOF, `calibrate_cv.py`):

| | Plain | Calibrated | Δ vs deployed, 95% CI |
|---|---|---|---|
| deployed (fpdual_v1) | 0.627 | 0.316 | – |
| peakformer | 0.627 | 0.317 | [-0.004, +0.006] |

Spectral scores alone, answer among the PubChem candidates (median 4,400 per molecule):

| Split | Score | fpdual_v1 MRR / top-1 | peakformer MRR / top-1 |
|---|---|---|---|
| holdout S2 | emb | 0.249 / 0.137 | 0.246 / 0.132 |
| holdout S2 | tani | 0.134 / 0.067 | 0.098 / 0.040 |
| np_examples S1 | emb | 0.255 / 0.152 | 0.218 / 0.088 |
| np_examples S2 | tani | 0.140 / 0.073 | 0.095 / 0.049 |

Validation top-1 by library (`scripts/val_by_library.py`, embedding):

| Library | n | fpdual_v1 | peakformer |
|---|---|---|---|
| enveda-180 | 14,594 | 0.494 | 0.578 |
| pluskal_ms2 | 6,934 | 0.566 | 0.608 |
| gnps | 2,422 | 0.600 | 0.606 |
| riken | 3,402 | 0.392 | 0.362 |
| mona | 846 | 0.531 | 0.475 |
| msdial | 388 | 0.454 | 0.412 |

## Reading

- The validation gain comes from the synthetic libraries (enveda-180, MSnLib), which make up
  70% of the validation rows. On natural-product-heavy libraries, on the holdout candidates and on
  np_examples (timsTOF natural products, the closest proxy to the test) the transformer is equal
  or worse.
- Likely cause: exact masses let the model learn the formula and scaffold patterns of the large
  synthetic libraries, where held-out structures share building blocks with training ones. That
  does not carry over to natural products.
- **Lesson for model selection:** the random-key isomer validation is not a proxy for the test.
  Select spectrum models on spectral-only answer rank against the PubChem candidates of
  np_examples and the holdout (the "spectral scores alone" table), or on a scaffold split.
- RunPod training of this design is not justified. Directions worth testing first: down-weight
  enveda-180 and MSnLib in sampling, mass-jitter augmentation, combining exact-mass tokens with
  the binned MLP input, and a scaffold-split validation.
