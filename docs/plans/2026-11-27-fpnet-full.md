# v17: FPNet retrained on all structures

Date: 2026-11-27. Branch: `exp/fpnet-full`. Submission ref 59005865, tag `sub/2026-11-27-fpnet-full`.

## Recipe

- `scripts/train_fpnet_abo.py --holdout '' --seed {7,8} --steps 40000`: no fold held out, no split exclusion, so every training structure is seen (the v11 lesson: the full-data model beat the fold-out one, 0.332 vs 0.316).
- Two seeds on RunPod (one GPU each), best checkpoint at step 36k for both. In-sample VAL: s7 np 0.901 / nplib 0.909 / syn 0.804, s8 np 0.905 / nplib 0.910 / syn 0.813 (no held-out number exists for these models).
- Kernel: v14 unchanged except `CASMI_FPNET=fpnet_abo_full_s7.pt,fpnet_abo_full_s8.pt`. Cost $2.83.

## Result

**LB 0.390** vs 0.376 (v14). Merged into `main`.

## Lesson

- Retraining on all structures pays again (+0.014): CV-selected recipes should be refit on full data before submission.
