# DreaMS analog features (overnight 2026-11-28)

Branch: `exp/dreams-analogs`. Authorised: RunPod embedding (~$1), Kaggle dataset upload from home,
one submission if the ranker CV improves and a local kernel smoke test passes.

## Compliance

- Embedding checkpoint fine-tune: "a refined subset of MoNA histogram-disjoint split ... and do not use any
  spectra from NIST20 for training" (Bushuiev et al., Nat. Biotechnol. 2025, Methods; PMC13090125). NIST20
  appears only as validation. Pretraining: GeMS (MassIVE GNPS, unlabelled).
- Host rulings (`docs/research/2026-11-25-host-rulings.md` on the research branch): DreaMS weights allowed
  (threads 745604, 760397).
- Weights used: `DreaMS_embedding_model_torchscript.pt` (huggingface.co/roman-bushuiev/DreaMS, md5
  83ca9ad5736a906e92af296a2cd0c02f).

## Leak and domain checks (analog best-of-10 Tanimoto, DreaMS vs binned cosine, paired)

| Query set | n mol | tmax binned → DreaMS | diff [95% CI] | t1 diff [95% CI] |
|---|---|---|---|---|
| holdout S2, all | 500 | 0.400 → 0.442 | +0.042 [+0.026, +0.059] | +0.041 [+0.020, +0.063] |
| holdout S2, IK14 not in MoNA | 118 | 0.361 → 0.401 | +0.040 [+0.005, +0.079] | +0.038 [+0.000, +0.079] |
| holdout S2, IK14 in MoNA | 382 | 0.412 → 0.454 | +0.043 [+0.022, +0.063] | +0.042 [+0.017, +0.067] |
| np_examples S2 (timsTOF, test pipeline) | 232 | 0.480 → 0.541 | +0.061 [+0.032, +0.089] | +0.059 [+0.024, +0.093] |

The MoNA set is a superset of the fine-tune data, so the non-MoNA row is the conservative estimate; the gain
does not depend on it. The holdout contains no timsTOF molecule; np_examples does, and the gain is larger there.

## Embedding

- `scripts/embed_dreams_ts.py`: TorchScript model + ported preprocessing (numpy and torch only). Parity with the
  dreams package: cosine >= 0.9999998 on 795 np queries and 5,200 references, identical NaN rows (spectra
  without peaks).
- 1,899,640 positive train spectra on RunPod RTX 4090 (pod `33izxkcjccyxg9`, $0.89/h): 1,207 s at batch 256
  (batch 1024 OOMs on the pairwise Fourier term), 11,049 NaN rows (0.58%).
- Output `data/interim/dreams/train_pos_emb.npy` (fp16, 3.9 GB), rows `train_pos_rows.npy`.

## Log

| Time | Step | Result |
|---|---|---|
| 11-29 22:17 | **gate: holdout 2-fold CV** (`cv_docweight.py --analogs --entropy --unweighted-only --taus 2.0`, n 1,679) | base S1 0.774 / S2 0.652; +dana S2 diff +0.000 [−0.007, +0.007] (agrees with LB 0.389 vs 0.390); +dfp +0.000 [−0.006, +0.006]; +dfp+dana −0.002 [−0.009, +0.005]. dfp not submitted. This CV predicted the dana LB; the np-direction CV (+0.017-0.021 for both) did not |
| 11-29 21:58 | ranker CV `--model mfpfo_fpnetabo2dfp` (dfp, dfp_gap, dfp_rank) | np→holdout 0.5594 (flat), holdout→np 0.9053 (+0.017); with dana 0.5634 / 0.9052. All spectrum scores carry ~0.3% gain importance |
| 11-29 21:53 | DreaMS → multifp MLP (`scripts/eval_dreams_fp.py`, 1.78M spectra, 8 epochs, 17 min on GTX 1650 Ti) | val soft-Tanimoto 0.299 (fold-out spectrum MLP 0.280). Standalone MRR@25, holdout S2: dfp 0.138, tani 0.115, tani2 0.117; z-sum tani+tani2 0.143 → +dfp 0.159, +0.016 [+0.009, +0.023]; not in MoNA (n 379) +0.008 [−0.004, +0.021], in MoNA +0.018. RR correlation with tani2 0.24-0.46 |
| 11-29 14:14 | **LB: submission 59093329 (kernel probe v18, tag `sub/2026-11-29-dreams-analogs`)** | **0.389** vs v17 0.390: flat. Not merged. Visible-test run 2.8 h (DreaMS stage ~5 min CPU); v17 attempt crashed at 142 s because the kernel mounted the previous code dataset version (push right after `datasets version`; wait for the new version before pushing) |
| 11-29 07:50 | local kernel smoke + parity, np_examples S2 full pseudo-comp (CPU, remapped DreaMS dir) | 37 min, 250 molecules written; dana vs offline: NaN pattern identical, dana_cos max abs diff 2.5e-6, dana_w >1e-3 on 0.09% of rows (analog tie order). MRR 0.987 is in-sample (bag trains on np_examples), not a score |
| 11-29 07:11 | deployment bag `ranker_mfpabo2sim3entdana_all_s0-4` (`--extra-train sim3000_s1_k0..k2 --danalogs`) | sim frames with dana: 644k / 651k / 675k rows |
| 11-29 07:01 | dana features for sim3000_s1_k0..k2 (S1, S2) | ~23 min per scenario unpaused, peak RSS 11.6 GB |
| 11-29 02:21 | ranker CV + `--danalogs` (tag dreams_dana) | np→holdout mix 0.5597 (S1 0.670, S2 0.532; flat, −0.0006); holdout→np mix 0.9091 (S1 0.776, S2 0.942; +0.021). No per-molecule CI (train_ranker keeps none) |
| 11-28 → 11-29 | ~20 h idle: both wait loops had broken exit conditions (pgrep self-match, tmux pane trailing blanks) | feature build had finished 11-28 05:36 |
| 02:52 | embeddings downloaded (403 s, 4 streams), md5 d6177540a4b374d89cf5d3c12bac5979; alignment vs package refs on 3,000 rows: cos >= 0.9999998, NaN rows agree | pod terminated, cost ~$0.62 (balance 5.17 → 4.54) |
| 02:43 | baseline ranker CV, deployed config (`train_ranker.py --model mfpfo_fpnetabo2 --analogs --entropy`) | np→holdout mix 0.5603 (S1 0.680, S2 0.530); holdout→np mix 0.8878 (S1 0.734, S2 0.926) |
