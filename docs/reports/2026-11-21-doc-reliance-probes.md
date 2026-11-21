# Documentation reliance: three leaderboard probes

Date: 2026-11-21. Branch `exp/doc-reliance-probe`. Question: why does a pipeline that scores
0.627 on the holdout CV mix reach only 0.317 on the public leaderboard, while the public lineage
reaches 0.465-0.496?

## Motivation

- The deployed ranker (`ranker_dualana_all`) puts 92% of its gain on documentation features:
  `lsid` 0.52, `pop_rank` 0.33, `pop` 0.07 (`results/ranker_dualana.json`). Spectral features
  share the rest.
- On the CV splits, the answer sits at median documentation rank 6 inside its 10 ppm PubChem window
  (holdout_2000_s0) and at rank 1 (np_examples). A documentation-only ordering scores MRR 0.31 on
  holdout and 0.77 on np_examples (`results/pubchem_recall.json`).
- The host's welcome post says the test includes "many molecules whose structures have not been
  previously described".

## Probes (each one changes a single thing relative to LB 0.317)

| Submission | Change | CV (holdout mix / np) | Public LB |
|---|---|---|---|
| 58654767 | current `main`: ranker + fragment rerank | 0.500 / 0.883 (ranker only) | 0.317 |
| 58663005 | documentation-only order (`CASMI_POP_ONLY=1`), no spectrum evidence | 0.31 / 0.77 | **0.110** |
| 58663003 | ranker without `lsid`, `lpmid`, `pop` (`ranker_dualananodoc_all`) | 0.438 / 0.681 | **0.295** |
| 58663704 | PubChem cap 20,000 instead of 5,000 (`CASMI_CAP=20000`) | - | **0.317** |

CV numbers are cross-split (train on one split, test on the other), from `train_ranker.py`.

## Reading

1. **The documentation prior collapses on the test.** It is worth 0.31 on holdout and 0.110 on
   the leaderboard. The test answers are much less documented than our CV answers.
2. **The spectral evidence transfers.** Full system minus documentation-only: +0.19 on holdout,
   +0.207 on the leaderboard. Almost all of the CV-to-LB gap comes from the prior, not from the
   spectral models.
3. **Documentation still helps a little** (+0.022 on the LB vs +0.06 on holdout and +0.20 on np), so
   dropping it is not the fix.
4. **The cap does not matter.** Widening the window changed nothing, consistent with the ranker
   never lifting poorly documented candidates into the top 25 anyway.
5. **Consequence for the gap to 0.45:** further gains must come from spectral evidence and from
   class-3 coverage. Our CV over-rewards documentation, so it over-values features that lean on it
   and under-values spectral ones.

## Why the planned offline diagnostic was dropped

The plan was to run the public frozen 0.465 pipeline on our holdout CV. Its FPNets, rankers and
candidate pool were trained on all of `train.parquet`, which contains our holdout molecules. Its CV
score would be inflated by leakage and could not be compared with ours. The three leaderboard
probes answer the same question without that leakage.

## Next

- **Test-calibrated CV:** reweight holdout molecules by the answer's documentation rank so that
  the documentation-only order scores ~0.11, as on the LB. Check that the reweighted CV then predicts
  the no-doc probe (0.295) and the full system (0.317). If it does, use it for every decision.
- Retrain the ranker on the reweighted molecules (`train_ranker.py --docweight` is the existing hook,
  with a new target profile).
- Invest in spectral evidence: forward model (ICEBERG/GLACIER retrained on allowed data),
  stronger fingerprint/embedding model, and a class-3 channel.
