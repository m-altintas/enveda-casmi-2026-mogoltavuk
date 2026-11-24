# Host rulings on data, weights and reproducibility (read 2026-11-25)

Source: competition discussion threads, read in the browser. Quotes are short excerpts of host replies.

## Allowed / forbidden (summary table in thread 748270, each row citing a host reply)

| Item | Ruling | Thread |
|---|---|---|
| train.parquet and models trained on it, redistributed artifacts | allowed | 745841 |
| Datasets non-commercial only by inheritance from train.parquet | allowed | 745072 |
| MassSpecGym and permissively licensed models trained on it; GLACIER / ICEBERG | allowed | 742991, 744338, 745841 |
| DreaMS weights, incl. `ssl_model.ckpt` | allowed | 745604, 760397 |
| ChEBI / LIPID MAPS, CFM-ID 4, PubChem, COCONUT, Enveda-180 Zenodo | allowed | 745841, 743774, 741857, 745072, 745148 |
| Newer GNPS / MassBank / MoNA releases, CC BY-SA records | allowed | 745228 |
| GNPS-NIST14-MATCHES | allowed (library matching and training) | 745832, 760376 |
| Historical CASMI records | allowed | 760376 |
| CC BY-NC data in prize-eligible solutions | allowed | 750330, 760376 |
| NIST and anything trained on it; newly created NIST-derived datasets | **disqualifying** | 744470, 745832 |
| LLM assistants, incl. sharing competition data and code with them | allowed | 760683 |

## Reproducibility (the binding constraint for reusing public artifacts)

- 760376: reproducibility is required; participants must provide the data and code to reproduce all parts of the
  solution, **including intermediate artifacts**, and document the sources of derived datasets.
- 760397: released weights may be used directly *provided the original training code and permitted data are
  available*; retraining with `ahmedberatozer/casmi26-training-code` (the FPNet training scripts, not bit-exact:
  two seeds unrecorded, some scripts edited after the runs) is permitted. Seed variability is tolerated.

Consequence: a public artifact is usable in a final submission only if its training code and data are public.
FPNet checkpoints: yes (training-code dataset). Artifacts with no published generation code (e.g. ranker training
rows `rank_train.npz`, `sim_rank_rows_nofp.npz`, Engine 1 priors) would have to be rebuilt.

## Validation caveat on the public lineage (748068, participant post)

The public lineage from ~0.37 to 0.43+ was selected on the public LB alone (~130 molecules, one molecule ≈ 0.008),
with no CV after the early versions; `fpnet_full1` was trained on all train data, so the pipeline cannot be
validated on held-out train data as built. A reply reports a popularity prior worth +0.50 on a library-molecule
CV but +0.075 on the LB, consistent with our own finding that CV over-rewards documentation.
