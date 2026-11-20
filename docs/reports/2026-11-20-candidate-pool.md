# Candidate pool: is the gap to the public notebooks a recall problem?

2026-11-20. Question: public notebooks around 0.46-0.50 rank a pool of training structures and
COCONUT (710,701 structures) first and use PubChem as a secondary channel. Our candidates come from
the PubChem tier (106 M structures), capped at the 5,000 best-documented structures per 10 ppm
window. Does our candidate source miss class-2 answers?

Short answer: no. Recall is not the problem; ranking among the candidates is.

## 1. Documentation cap

For 2,000 random class-2 proxy structures (COCONUT, in the tier, no training spectrum, mass
157-1,159 Da), the structure's rank in its own 10 ppm window when sorted by documentation:

| cap per window | proxy structures lost |
|---|---|
| 500 | 21.1% |
| 2,000 | 5.8% |
| **5,000 (ours)** | **0.9%** |
| 20,000 | 0.0% |

Windows hold a median 3,648 structures, of which a median 38 are COCONUT. Ranked by documentation,
the proxy structure is in the top 25 of its window 31% of the time, and in the top 25 of the
window's COCONUT structures 71% of the time. (Circular for COCONUT structures by construction, but
it shows how strong a membership prior is if class 2 is mostly COCONUT.)

CV answers in COCONUT: np_examples 99%, holdout 76%.

## 2. COCONUT structures missing from the tier

Pool files: `ahmedberatozer/casmi26-v2-pool` (`pool_meta.parquet`) and the aligned
`dmitriigluzdov/casmi26-pubchem-popularity-prior` `pool_*` arrays, in `data/external/pool/`.

Pool `src`: 1 training structure (248,440), 2 COCONUT only (436,515), 3 both (25,746).

Matched on the pool's own `key`, 47,553 COCONUT-only structures in the test mass range (11.3%)
are absent from the tier. That number is wrong: for those rows the pool key often differs from
the InChIKey14 that RDKit 2026.03.3 computes from the pool SMILES.

| sample (1,000 rows) | key = RDKit key | mass = RDKit exact mass |
|---|---|---|
| COCONUT only, not in tier by pool key | 35.4% | 100% |
| COCONUT only, in tier | 99.0% | 100% |

With RDKit keys, 32,909 of them are in the tier. Truly missing: 14,644 COCONUT-only structures,
3.5% of the COCONUT-only structures in the mass range. Expected gain from adding them is at most
about 0.01 LB (class-2 share x 3.5% x ~0.4 MRR), and CV cannot measure it because CV answers are
training structures. Deferred. Files: `data/interim/pool_in_tier.parquet`,
`data/interim/pool_rdkey_missing.parquet`.

Lesson: third-party keys must be recomputed before joining; a key mismatch looked like an 11% recall
gap.

## 3. Pool first in the ranking

Cross-split CV with the dual ranker, candidates that are COCONUT or have a library spectrum moved
above all others:

| split | ranker | pool first | pool only, by embedding |
|---|---|---|---|
| np S1 | 0.691 | 0.703 | 0.501 |
| np S2 | 0.921 | 0.915 | 0.481 |
| holdout S1 | 0.537 | 0.550 | 0.470 |
| holdout S2 | 0.465 | 0.416 | 0.335 |

Pool first hurts S2: library structures are never class-2 answers, and 24% of holdout answers are
not COCONUT. Not adopted.

## 4. What the public ablations say

alex chilton's "What Moved the Board: 60 Arms" lists 170 submissions with one-knob arms. Relevant:

- canqiang E006: adding the PubChem join (with the popularity weight set to 0) dropped 0.440 to
  0.405. A pool-based pipeline was already at 0.44 without PubChem.
- Of 60 one-knob arms, 4 gained more than +0.002 and none more than +0.006. The climb from 0.44 to
  0.495 came from stacking public components (two engines with analog-derived candidates, ICEBERG
  and GLACIER forward models, a neural spectrum scorer fused by reciprocal rank, an external-library
  rank-1 overlay, a neighbour network at +0.004).
- Retraining the public fingerprint networks on their own lost 0.007-0.024.

np_examples is entirely class 1: all 250 structures also have spectra in other public libraries
(riken 246, gnps 233, mona 231, ...). It cannot represent class-2 difficulty.

## 5. Open probe

Our ranker leans on documentation (lsid, lpmid). A ranker without documentation features
(`ranker_dualnodoc`) loses in CV (holdout mix 0.479 to 0.380, np 0.875 to 0.569; Kaggle-path parity
on np S2 0.569 vs CV 0.560). If the hidden test is much less documented than CV, the LB could still
rise. Prepared as kernel `maltintas/casmi-mogoltavuk-probe` (`build/kernel_probe`), not uploaded.
