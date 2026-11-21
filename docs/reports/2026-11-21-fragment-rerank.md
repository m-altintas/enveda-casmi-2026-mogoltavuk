# Fragment-explained peaks as a second-stage rerank

2026-11-21. The candidate-pool report concluded that recall is not the gap: the answer is usually
among the candidates, but the ranker cannot separate it from same-mass isomers. Its signals are
documentation, the spectrum-model scores and analog support; none asks directly whether a
candidate structure accounts for the observed fragment peaks. This experiment adds that signal.

## Method

In-silico fragmentation in the spirit of MetFrag [Wolf et al. 2010; Ruttkies et al. 2016],
implemented with RDKit in `casmi.fragments` (no Python port of MetFrag exists; MetFrag itself is
Java/CDK).

1. **Fragments.** The candidate's heavy-atom graph loses up to *d* bonds; each connected
   component is a fragment. One cut splits a chain; two cuts open a ring or cut out a middle
   piece. A fragment's neutral mass is the sum of its atoms' monoisotopic masses plus their
   implicit hydrogens.
2. **Ions.** Fragment ion m/z = neutral mass ± proton (by ionization mode) with a hydrogen shift
   of −2…+2 H, standing in for the hydrogen rearrangements plain cleavage cannot produce.
3. **Explained peaks.** A fragment peak (the 64 strongest, excluding the precursor region) is
   explained when an ion lies within 15 ppm (floor 0.003 Da). The depth-weighted score `fragw`
   credits a peak 1 if a one-cut fragment explains it and 1/2 if only a two-cut fragment does
   (fewer cuts, more plausible: the role of MetFrag's bond-energy penalty), weighted by
   sqrt intensity and averaged over the molecule's spectra.
4. **Rerank.** Each molecule's top 50 candidates by the ranker are reordered by
   z(ranker score) + 0.3 · z(fragw), z-scores within the molecule's top 50. Candidates below the
   top 50 keep their order.

## Evaluation

Holdout two-fold CV (`scripts/cv_docweight.py --dump` for out-of-fold ranker scores,
`scripts/build_fragment_scores.py`, `scripts/eval_fragment_rerank.py`). Weights and stage-2 models
are fitted on one fold and evaluated on the other. Paired bootstrap on per-molecule mix
(0.2 S1 + 0.8 S2), 2,000 resamples.

**First pass (15 ppm, H shift 2), linear rerank, mix difference to the ranker alone:**

| score | Δ mix | 95% CI |
|---|---|---|
| fragw (depth 1 and 2, weighted) | +0.009 | [+0.005, +0.014] |
| frag2 intensity share | +0.008 | [+0.003, +0.013] |
| frag1 intensity share | +0.007 | [+0.003, +0.010] |
| frag3 intensity share | +0.005 | [+0.001, +0.009] |

Fragment score alone ranks the answer at MRR 0.29-0.33 within the top 50 (random order: about
0.07), so the signal is real but weaker than the ranker; it helps as a tiebreaker. Three cuts
score below two (more fragments, more chance matches). A stage-2 LambdaRank on the same features
did not beat the linear blend (+0.005, CI includes zero).

**Robustness (fragw, Δ mix):**

| ppm \ H shift | 0 | 1 | 2 |
|---|---|---|---|
| 5 | +0.001 | +0.009 | +0.008 |
| 10 | +0.001 | +0.009 | +0.009 |
| 15 | +0.001 | +0.009 | +0.009 |
| 25 | −0.001 | +0.008 | +0.009 |

A plateau over tolerance; without hydrogen shifts the effect vanishes, as expected from cleavage
chemistry. The defaults chosen before the sweep (15 ppm, shift 2) were kept, so the sweep does
not select the reported number.

**Fixed weight 0.3 with the shared `casmi.fragments.rerank` (the inference code path):**
S1 0.728 → 0.737, S2 0.590 → 0.599, mix 0.617 → 0.627, CI [+0.005, +0.014].

**Where it helps:** low-documentation answers (no PubMed, lsid ≤ 2.5; n = 223, S2):
0.500 → 0.540, Δ +0.040, CI [+0.024, +0.059]; other answers +0.005. The answer moved up for 199
molecules and down for 93. The low-documentation band is the closest CV proxy for class-2 test
molecules, where documentation carries the least information.

## Kaggle path

`kaggle/predict_v2.py` runs the stage after the ranker (`CASMI_FRAGMENTS=0` disables it). It uses
the same `casmi.fragments` functions as the CV builder, scores structures in a process pool,
stops at a 90-minute budget (unscored candidates count as z = 0) and falls back to the ranker
order if the stage raises.

Pseudo-competition np_examples S2 (full library, ranker trained on holdout, official metric):

| run | MRR@25 |
|---|---|
| gate 0.9, no fragments (v4 setting) | 0.884 |
| gate off, no fragments (LB 0.302 setting) | 0.938 |
| gate off, fragment rerank | 0.938 |

The stage scored 12,312 candidates in 27 s (3 unparseable). np_examples is entirely class 1 and
near ceiling in S2, so a neutral result there is expected; the CV gain sits in the
low-documentation holdout answers. The 0.884 → 0.938 gate effect on this out-of-sample set
agrees with the gate-off leaderboard probe.

**Leaderboard:** gate off with the fragment rerank scored **0.317** (gate off alone: 0.302;
probe kernel v2, submission 58654767). On Kaggle the stage scored 20,000 candidates in 64 s with
none missing. With about 124 public molecules, +0.015 is roughly two answers moving to rank 1;
the direction agrees with CV. Merged into `main`; tag `sub/2026-11-21-fragment-rerank`.

## Limits

- Adducts other than [M+H]+ / [M−H]− are scored with the protonated/deprotonated carrier; sodium
  and water-loss adducts get noisier scores (same in CV and inference).
- No neutral-loss rules or rearrangements beyond hydrogen shifts.
- Structures above 80 heavy atoms are not scored (z = 0).
- Gains are measured on the holdout CV proxy; the public LB has about 124 molecules.

## References

- Wolf S, Schmidt S, Müller-Hannemann M, Neumann S. In silico fragmentation for computer assisted
  identification of metabolite mass spectra. BMC Bioinformatics 11:148 (2010).
  https://pmc.ncbi.nlm.nih.gov/articles/PMC2853470/
- Ruttkies C, Schymanski EL, Wolf S, Hollender J, Neumann S. MetFrag relaunched: incorporating
  strategies beyond in silico fragmentation. J Cheminform 8:3 (2016).
  https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4732001/
