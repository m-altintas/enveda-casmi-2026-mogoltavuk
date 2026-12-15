# CASMI 2026 post-mortem

Team MogolTavuk, written 2026-12-15 after the private leaderboard was published.

## 1. Outcome

| | Public | Private | Private rank |
|---|---|---|---|
| Final pick 1, LB slot: `pub532g` (public 0.532 stack + GLPN) | 0.532 | 0.370 | 1584 / 7,424 |
| Final pick 2, prize slot: `pub531pg` | 0.524 | 0.365 | |
| Best private submission (not picked): `pub532gpb`, `pub532xp` | 0.523 | 0.371 | about 1029 |
| Best submission from our own pipeline: `v18` | 0.389 | 0.347 | |
| Winner (MarvinTMB) | 0.529 | 0.509 | 1 |
| Bronze cut-off (rank 742) | | 0.374 | |

No medal. Selecting the best private submission would not have changed that. 835 teams finished at
exactly 0.370; nearly all of them ran forks of the same public notebook stack.

The public leaderboard was computed on about 124 molecules, the private one on about 276. One molecule
moving into or out of rank 1 changes the public score by about 0.008 and the private score by about
0.0036.

## 2. Timeline

| Dates | Phase | Public range |
|---|---|---|
| 11-19 to 11-29 | Own pipeline: PubChem/COCONUT candidates, library cosine, a dual-head spectrum model (fingerprint + embedding), analog support, a LightGBM LambdaRank ranker, fragment rerank, FPNet retrained by us, entropy library, Engine 2 RRF fusion. Calibrated CV built on np-examples and a structure holdout. | 0.298 to 0.390 |
| 12-01 to 12-14 | Switch to the public notebook stack (0.514, then 0.517, 0.521, 0.531, 0.532). Our work moved to arms on top of it (own Engine 2 rows, own analog ranker, D3 isomer ranker, GLPN, C2X, C2P) and to a prize-eligible variant. | 0.463 to 0.532 |

All submissions, with public and private scores, are in
[`results/submissions_public_private.csv`](../../results/submissions_public_private.csv).

## 3. Public versus private

| Line | Submissions | Public range | Private range | Mean public − private | Slope of private on public | Pearson r |
|---|---|---|---|---|---|---|
| Own pipeline (11-20 to 11-29) | 21 | 0.110 to 0.390 | 0.130 to 0.347 | 0.030 | 0.82 | 0.95 |
| Public stack (12-01 to 12-13) | 28 | 0.463 to 0.532 | 0.315 to 0.371 | 0.146 | 0.28 | 0.53 |

The slope and correlation exclude the documentation-only probe (public 0.110).

Selected rows:

| Submission | What changed | Public | Private |
|---|---|---|---|
| doc-only probe | PubChem popularity order, no spectrum evidence | 0.110 | 0.130 |
| frag w 0.6 | fragment rerank weight 0.6 | 0.323 | 0.283 |
| fpdual_iso | same-formula negatives in the contrastive model | 0.323 | 0.307 |
| v9 | multi-fingerprint model + 5-seed ranker bag | 0.331 | 0.290 |
| v10 | v9 + 2,000 simulated-novelty molecules in ranker training | 0.316 | 0.305 |
| v12 | + FPNet retrained by us | 0.354 | 0.325 |
| v13 | + entropy library and analog features | 0.373 | 0.339 |
| v17 | FPNet retrained on all structures | 0.390 | 0.339 |
| v18 | + DreaMS analog features | 0.389 | 0.347 |
| pub514 | public 0.514 stack, verbatim | 0.514 | 0.365 |
| pub514e2pv0 | pub514, Engine 2 from our ranker only | 0.465 | 0.365 |
| pub517nq20 | blank the 80 lists with the highest p_absent | 0.467 | 0.315 |
| pub521 / pub521s | 0.521 stack, without / with the D3 isomer ranker | 0.521 / 0.508 | 0.363 / 0.356 |
| pub531 | public 0.531 stack, verbatim | 0.531 | 0.364 |
| pub532 / pub532g / pub532x | 0.532 stack, + GLPN, + C2X | 0.532 | 0.370 |
| pub531pg | prize slot (own analog ranker + own Engine 2 rows + GLPN) | 0.524 | 0.365 |
| pub531pgw | pub531pg with Engine 2 from our ranker only | 0.463 | 0.367 |
| pub532gpb / pub532xp | + C2P prior swap on all lists | 0.523 | 0.371 |

## 4. Findings

**F1. On our own pipeline the public leaderboard was a usable signal; on the public stack it was not.**
Across the 21 own-pipeline submissions private tracked public closely (slope 0.82, r 0.95). Across the
28 public-stack submissions the slope was 0.28 and the correlation 0.53. Public gains of +0.12 bought
+0.018 private: from v18 (0.347) to pub514 (0.365). The public stack had been assembled by many teams
accepting small public-score gains on the same 124 molecules, so most of its public lead was fitted
to them. The 1st-place author and the 2nd-place team reached the same conclusion before the deadline
and acted on it; we did not.

**F2. Where calibrated CV and the public leaderboard disagreed, CV was right both times.**
`fpdual_iso` was preferred by CV (+0.007) and tied on public (0.323); private was +0.024 over the
fragment-weight submission with the same public score. `v10` (simulated-novelty training rows) was
preferred by CV (+0.007) and lost 0.015 on public, so it was not merged; private was +0.015 over v9.
In both cases we followed the leaderboard.

**F3. The prize-line decision rested on a public-only effect.**
`pub531pgw` (Engine 2 from our ranker only, no third-party ranker cache) scored 0.463 public. We
concluded that the third-party ranker was worth 0.061 and that a fully clean prize variant was not
viable. On private it scored 0.367, above the submitted prize pick `pub531pg` (0.365). The same holds
for `pub514e2pv0`: 0.465 public, 0.365 private, equal to `pub514`. The cleaner variant was at least as
good.

**F4. Large effects transferred, small ones did not.**
The novelty-gate probe lost 0.050 public and 0.049 private (the gate drops solvable molecules). D3 lost
on both boards (−0.013 public, −0.007 private). Every arm of 0.001 to 0.009 public (GLPN, C2X, C2P,
knob variants) landed within ±0.001 private of its base. The rule set on 12-14 (ignore gains smaller
than one rank-1 molecule) was correct, but it was applied only to the last arms, not to the switch to
the public stack.

**F5. Our own pipeline was improving at the rate of the public stack's private score.**
From 11-21 to 11-29 private rose from 0.276 to 0.347 (+0.071 in eight days); the public stack added
+0.006 private in its last two weeks (0.365 to 0.371). The spectrum-side changes (multi-fingerprint
target, retrained FPNet, entropy library, full-data refits) carried that gain.

## 5. How the top solutions differ

| | 1st (MarvinTMB, 0.509) | 2nd (Ignis in Specu, 0.486) | 6th (solo, 0.455) | 18th (0.438) | Us (0.370) |
|---|---|---|---|---|---|
| Base | own, from scratch | own end-to-end model | own | own | public stack |
| Isomer evidence | three forward-model families (fragmentation DAG, axial transformer, tree cross-attention) | GLACIER fine-tuned on real spectra, FPNet retrained on 31.5M spectra | round-trip spectrum/structure encoder, forward and inverse judges | five forward-model families trained from scratch, peak-level re-ranker | public scorers + GLPN |
| Class 3 (not in any database) | Transformer samples 512 SMILES, ranked by log p(mol given spectrum) − log p(mol); +0.084 private from non-catalogue molecules | Qwen3.5-0.8B writes formula then SMILES from encoded peaks; 29M simulated spectra | analog-conditioned SMILES writer | label-shift offset for generated candidates | generator tried once (v16), dropped |
| Popularity prior | removed at ranking time (dropping 28 popularity features cost 0.013 private) | moderate | | smaller prior weight on timsTOF queries | used throughout the stack |
| Decision layer | 29 parameters: reorder within formula, then interleave catalogue and de novo through a 6-feature absence gate | joint formula and SMILES likelihood | two LightGBM rankers, softmax temperatures | LightGBM + listwise networks over 85 features | hand-set fusion weights and swap rules |
| Use of public LB | ignored; picked by principle | dropped the 0.569 fusion with the public stack (0.427 private) | worried about overfitting, still left 0.483 unpicked | veto only | primary selection signal from 12-01 |
| Validation | strictly disjoint splits; SwapGuard: shuffling spectra across queries must drop MRR to ≤ 0.100 | held-out molecule groups, seeds of simulated structures removed | paired standard errors on 1,205 to 4,538 cases | structure-grouped folds, external sets, pre-registered readings, shuffled-spectra placebos | calibrated CV (dropped after 11-29) |

Common to the top four: every one trained its own model of the physics or the inverse problem, and
every one judged a change on validation it trusted more than the public score.

## 6. The 1st-place repository

Source: github.com/CarsonBurke/casmi (MIT), tag `v13-winning-submission`.

- **Scale.** Work started on 2026-10-01, 7,296 commits (189 in October, 5,017 in November, 2,090 in
  December) and about 149k lines of Python under `src/` on `main`. 77 Kaggle submissions in total
  (we made 55).
- **Agent instructions** (`AGENTS.md`). Iterate in large steps and run each idea at its best before
  judging it; marginal gains are not the goal. For each component ask whether the final output can
  still be 100% correct after it, and if not, what is lossy. Understand the details before changing
  anything. Treat ensembles, legacy models and bloat as signs of a deeper problem. The only
  documentation is run results, as numbers, without narrative; no code comments.
- **Records.** `results/2026-W40.md` to `W50.md` (about 0.9 MB) hold one line per run: name, status
  and numbers. Several runs are pre-registered predictions that are then checked and marked as missed.
  Placebo controls (shuffled spectra, shuffled neighbours) accompany most claims.
- **Infrastructure.** A local GPU host with a job queue and memory limits (`scripts/host/`), a release
  manifest for Kaggle packaging, and explicit cache-key schemas.
- **What he names as weak.** A LightGBM ranker that saw only scalar features, z-scoring across five
  physics engines, a de novo model that used only the first formula, and accumulated documentation that
  led his agents to "narrativize". He deleted all documentation and comments outside the run records.

## 7. Lessons

Technical:

1. The ranking problem is ordering isomers. Our own error analyses showed this (11-23: an oracle
   within-formula order is worth +0.13; 12-03: 92-96% of wrong rank-1 picks are same-formula isomers). Every top
   team invested in models that score fragmentation for a specific structure. We tested open
   forward-model weights (ICEBERG, GLACIER) and fine-tunes of them, but never trained a forward model of
   our own from scratch.
2. Class 3 needs a generator trained at scale. Our generator (analog edits) was evaluated on
   np-examples, which are class 1, and dropped after one probe. Two of the top three teams used a
   learned SMILES writer trained on millions of simulated spectra.
3. Popularity priors do not transfer to the test. Our doc-reliance probes (11-21) and the winner's
   ablation agree. We measured this early and still adopted a stack that relies on them.

Process:

4. Keep one final slot for a pipeline whose every component we can train and explain.
5. When CV and a small public leaderboard disagree, follow CV unless the CV is shown to be wrong.
   Calibrate the expected public noise (one molecule ≈ 0.008 here) and treat anything smaller as zero.
6. Before adopting a public stack, estimate how many of its public gains could be selection noise:
   count the accepted steps and their sizes.
7. Pre-register the expected effect of an experiment and pair claims with a placebo control.
8. A clean variant that loses on a 124-molecule public set is not proven worse.

## 8. What we would do differently

- From 11-29: continue the own pipeline (v18, private 0.347, rising +0.07 a week) with a forward model
  trained from scratch for isomer scoring and a simulated-spectra generator for class 3, and submit
  public-stack forks only as a measurement.
- Final picks: one own-pipeline submission chosen by CV, one public-stack submission.
- Prize slot: the fully clean variant (`pub531pgw`), which scored higher private than the one we
  submitted.
