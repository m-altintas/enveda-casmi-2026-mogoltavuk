# Prize audit of the pub517 stack (2026-12-03)

Base: `maltintas/casmi-mogoltavuk-pub517` (LB 0.517) = dennis6886 parent-spectrum-reranking v11 = josepedrosolano
casmi26-v66ag V1 reproduced from public inputs. Same frozen 0.465 core as pub514 (FROZEN_SHA256 d1e757c2), so the
pub514 audit (`2026-12-01-pub514-anatomy.md`, host ruling 760376/760397: released weights are usable when their
training code and permitted data are public) carries over; this note covers what changed and what is still open.

## What pub517 adds over pub514
Inputs: + `ishankarnick/casmi26-vtpid`; − `ahmedberatozer/casmi26-glacier`, `-iceberg` (the same packages come from
the v4g reproduction assets). Notebook-embedded files from v66ag's public output (Apache 2.0):
`analog_core.py`, `analog_fpnet.py`, `analog_gen.py`, `frag_rescore.py` (code) and `analog_ranker3.txt`
(LightGBM lambdarank, 20 features: neighbour counts/scores, edit steps, fragment scores, fold-safe FPNet z/ranks).

## Component verdicts
| Component | Training code + data public? | Verdict | Action for the prize variant |
|---|---|---|---|
| megayak `sim_rank_rows_nofp.npz` | no description | replaced | our rows (`maltintas/casmi-mogoltavuk-e2rows-all`, 1.01M rows); probe confirms ours load (pub517p) |
| hengck23 DreaMS fill | no description | absent | probe: no `dreams_np_*.npy` visible in this lineage |
| prvsiyan `rank_train.npz` | builder public (github cubres, `make_ranker3.py`); the two FP-logit caches (A 250×6930, B 569×6930) have no bound producer | **partial** | keep with disclosure, or `w_pv = 0` (cost ~0.03 on pub514). Decide before the final pick |
| prvsiyan fp-models-v2 | trainer sources + hashes public (github cubres) | clean | — |
| v66ag `analog_ranker3.txt` | **no**: the author has no public dataset; v66ag's only private input supplies it; "trained on held-out library molecules" | **risk** | measure `ANALOG_ON = False` on LB; if the cost is above noise, retrain our own ranker with the public analog code |
| v66ag analog code, `frag_rescore.py` | code, Apache 2.0; frag_rescore is untrained | clean | — |
| ishankarnick vtpid | `ishankarnick/casmi26-vt-training-code` (`export_pid.py`) | clean | — |
| sanpier catalogue-experiment | partial, license unknown | **unused** | attached but never read: drop from the prize kernel |
| everything else | as in the pub514 audit | clean | — |

## Next
1. Arm `pub517p2` = pub517p with `ANALOG_ON = False` (and the VT x analog agreement cell off) and without the
   catalogue-experiment input: one submission measures the analog channel's share.
2. If it costs more than ~0.004 (one public molecule), build analog-ranker training groups from our splits with
   `analog_core` / `analog_gen` and refit the lambdarank (features are defined in the file header).
3. `rank_train.npz`: keep and disclose unless the host rules otherwise; `w_pv = 0` is the fallback.
