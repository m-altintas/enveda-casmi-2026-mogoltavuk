# Overnight run, 2026-11-19/20

All numbers are MRR@25 on our CV splits (leak-free: the fingerprint model never saw a CV
structure; rankers are trained on one split and scored on the other). "mix" = 0.2·S1 + 0.8·S2,
the class mix the public-board probe suggests (class 1 ≈ 20%). np = np_examples (250 molecules,
same pipeline as the hidden test, CI ≈ ±0.04); holdout = holdout_2000_s0 (2,000 molecules from
the natural-product libraries, CI ≈ ±0.015).

## 1. PubChem candidate recall (`results/pubchem_recall.json`)

| split | recall 5 ppm | recall 10 ppm | candidates 10 ppm (median / p90) |
|---|---|---|---|
| np | 0.96 | 0.98 | 5,527 / 14,167 |
| holdout | 0.83 | 0.85 | 3,470 / 12,158 |

The answer is almost always in the PubChem window. The task is ranking thousands of isomers.

## 2. Ranking, step by step

| method | np S1 | np S2 | np mix | holdout S1 | holdout S2 | holdout mix |
|---|---|---|---|---|---|---|
| library search only (baseline) | 0.913 | 0 | 0.18 | 0.716 | 0 | 0.14 |
| documentation only (ln substances + ln PubMed) | 0.78 | 0.77 | 0.77 | 0.34 | 0.31 | 0.31 |
| LambdaRank: library + documentation | 0.77 | 0.89 | 0.86 | 0.48 | 0.34 | 0.37 |
| + mass error, natural-product flags | 0.68 | 0.89 | 0.85 | 0.49 | 0.40 | 0.42 |
| + fingerprint model (final) | **0.72** | **0.92** | **0.88** | **0.52** | **0.43** | **0.45** |

Kaggle code path check: `kaggle/predict_v2.py` run unchanged on pseudo-competition folders
built from np (`scripts/make_pseudo_comp.py`), scored with the unmodified official metric:
S1 0.723, S2 0.931 (CV said 0.721 / 0.920). Inference code reproduces CV.

## 3. What we learned

- **Documentation is the dominant signal.** Among thousands of same-mass PubChem structures,
  the best-documented one is very often the answer (np: 66% top-1 with no spectrum at all).
- **"Has a library spectrum" is negative evidence for class 2.** In S2 the answer never has a
  library spectrum; the ranker learns to push library structures down. This is the definition
  of class 2, not a leak, but it costs S1: the S1/S2 balance is set by the 0.2 class-1 weight.
- **Rank-1 protection did not transfer.** A rule "library cosine ≥ τ goes first" helped holdout
  (+0.017 at τ = 0.95) and hurt np (np cosines never exceed 0.97; lower τ hurts S2). Left off.
- **The fingerprint model is weak alone** (val soft-Tanimoto 0.236, MRR alone ~0.04) but adds
  +0.02 to +0.03 on top of documentation in both directions.

## 4. Risks, in order

1. **Class-2 documentation bias.** CV molecules all have public spectra, and spectral-library
   depositors add PubChem substance records. Real class-2 molecules (no public spectra) are
   probably less documented, so S2 = 0.92 is optimistic. PubMed-only documentation (not inflated
   by spectral depositors) still gave 0.74 on np, so the signal is not only an artefact. Only
   the public board can tell.
2. **Class 3 scores 0** by construction (the answer is not in PubChem).
3. Test is timsTOF; the fingerprint model trains on mixed instruments.

## 4b. Code review (python-reviewer agent) and what was done

No crash in the Kaggle path and no leak of held-out answers found. Fixed: stale-fingerprint
check in CV scoring, guard when the ranker expects fingerprint scores that are missing, the
raw-key join now uses the same (modal) key in CV and inference, safer RDKit wheel install and
input-directory discovery. Open, by design or for later:
- **Treat holdout as the honest estimate.** np_examples are known natural products, and the
  holdout-trained ranker leans on the COCONUT flag; hidden class-2 molecules may be less
  "famous". Ablation: dropping the mass/NP features moved np mix 0.850 to 0.863 and holdout
  0.419 to 0.365, so the flags help holdout and do not inflate np.
- At test time the fingerprint model has seen class-1 answers' other spectra (CV never lets it).
  The ranker under-weights `tani`, so the expected effect is small but positive for class 1.
- Tautomer duplicates (different raw key, same metric key) can take two of the 25 slots in
  both CV and inference; deduplicating on the metric key is a cheap later gain.

## 5. Ready for Mehmet's approval (nothing was uploaded or submitted)

- `build/kaggle_dataset/` = new version of the private dataset `maltintas/casmi-mogoltavuk-code`
  (src, structures.parquet, ranker.txt, fpmodel.pt; 59 MB).
- `build/kernel_v2/` = private script kernel using that dataset plus
  `dmitriigluzdov/casmi26-pubchem-popularity-prior` (public; PubChem/NLM, LOTUS CC0, NPAtlas
  CC BY-NC, allowed per the host) and `metric/rdkit-2026-3-3-wheel`. CPU, no internet.
- Local run on the visible test: 400 molecules in 1 min 48 s (12 cores).
- Two approvals needed: (a) upload the dataset version and push the kernel, (b) one submission.

## 6. Next ideas, by expected value

1. Submit v2 to measure the class-2 documentation bias on the real board (one number decides
   how far to trust S2).
2. Better fingerprint model (MIST-style formula-aware peaks, contrastive retrieval head), and a
   forward model (ICEBERG) on ranks 2-25.
3. Class-3 channel (analog generation) gated by "no good PubChem candidate".
