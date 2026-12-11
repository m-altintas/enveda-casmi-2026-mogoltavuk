# Public notebooks 2026-12-09 to 12-11: the 0.532 step (2026-12-11)

Sources: `ref/nb_1211/*` (5 kernels pulled 2026-12-11 with metadata). Kernel listing by hotness, votes, date and
search terms ("0.53", "0.54", "swap", "fusion") returned only 7 competition kernels run after 2026-12-09 06:00 UTC,
so public activity has dropped sharply. Confidence labels as in the 12-09 scan (M = submission ref quoted,
A = author claim, T = title only).

## 1. Headline
- **Top public score with evidence: 0.532** (cosmorin "Iter17 R2-25 KEEP1", ref 59614013, M; banany v7 reproduced
  0.532, M). Nothing higher has evidence.
- The 0.532 code is the 0.531 notebook (sanpier) plus **one new cell** before the final proof cell: all 40 other
  code cells are byte-identical to our `pub531` (checked by hash). banany 0.532 v7 and mizeroluckygall "twelve-model"
  carry the same cells.

## 2. What the new cell does (`neon17_12arch_fdb`, cosmorin)
- Bridges the four cached e160 neural scores (V10, V9, V7 CrossPhys, V11) from `_C2_E160_STATE`, so no extra GPU
  time for them.
- Scores the final top 25 with **eight scorers cosmorin trained** (EM-FPFormer, SpecConvResNet, CrossAttn-SpecMol
  v3, IsoSet-CrossAttn v2, MolGraph-2D v2, AtomPeak-Bridge v1, FragDiff-EMFormer v2, FragDiff-Bridge v1; dataset
  `cosmorin/casmi26-neon-3neural-scorers`, CC0-1.0).
- Fusion: 0.55 own eight + 0.45 cached four, `0.75 * z + 0.25 * RRF_k4`, then `-log(1+i) + 0.31 * sig` on
  **ranks 2-25 only**; rank 1 locked; lists with `library_max >= 0.80` skipped; session guard 8.75 h; fail-closed.
- In the commit all 12 visible molecules are library-shielded, so the file is unchanged and a 4-molecule CUDA self
  test runs instead.

## 3. Pending arms from the 12-09 scan, now read
| Arm (on 0.531) | Notebook | LB | Conf. |
|---|---|---|---|
| `C2_CAP` 20 | banany 0.532-explained v1 | 0.531 (= base) | M |
| `C2_LIB_GUARD` 0.70 | banany v2 | 0.531 | M |
| 3-of-4 agreement (`C2_AGREE_A 3`) | banany v3 | 0.531 | M |
| 3-of-4 + cap 40 | banany v6 | **0.527** (-0.004) | M |
| guard 0.95 | banany 0.522-explained v30 | 0.531 | M |
| arm b (ICE-covered lists too) | banany v26 | 0.531 | M |
| arm c made real | banany v27 | 0.531 | M |
| equal-weight margin | banany v31 | pending | - |
| MQS10 | gaozheng123 | no new evidence | T |

The swap's knobs are flat, except that swapping many more leaders hurts. The only measured gain since 12-09 is
the twelve-scorer fusion on ranks 2-25.

## 4. Prize provenance of the new cell
- The weights are CC0 and public. No training code is published, and the dataset says only "self-trained, zero
  leakage from the competition test labels". The training data are not named; the docstring benchmarks mention
  `ext_gnps`, `ext_massbank` and "Track A val_main".
- The method note `cosmorin/silver-method-note-casmi26-0-532-guarded-fusion` could not be pulled (private or
  removed).
- This puts the eight scorers in the same risk class as v66ag's `analog_ranker3.txt` (public weights, no training
  code), which we replaced in the prize line. jnliang's four scorers, by contrast, have public training code.

## 5. Arms built 2026-12-11
- **pub532** = cosmorin's notebook verbatim (same 24 datasets, kernel source, docker image, T4). LB track.
- **pub532p** = pub531p + the neon17 cell before the proof cell (+ the neon dataset). Prize track only if the
  provenance above is accepted.
