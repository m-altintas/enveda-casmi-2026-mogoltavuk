# Prize provenance of the pub531pg kernel (2026-12-11)

Kernel: `maltintas/casmi-mogoltavuk-pub531pg` = pub531p (sanpier's 0.531 notebook with our analog ranker, our
Engine 2 rows and the catalogue input removed) + the GLPN arm (`scripts/build_glpn_arm.py`). Submitted 2026-12-11
(ref 59701892). Rules basis: `docs/reports/2026-11-21-prize-eligibility.md` (MIT winner licence, carve-out for input
data and pretrained models, NIST and NIST derivatives forbidden, reproducibility with allowed data and tools) and
the host ruling cited in `docs/research/2026-12-03-pub517-prize-audit.md` (released weights are usable when their
training code and permitted data are public).

## Inputs and verdicts
| Input | What it is | Training code and data | Licence | Verdict |
|---|---|---|---|---|
| `maltintas/casmi-mogoltavuk-analog-ranker` | our analog lambdarank (`analog_ranker_mt.txt`), replaces v66ag `analog_ranker3.txt` | ours (`build_analog_rows.py`, `train_analog_ranker.py`), train.parquet identity split | ours | clean |
| `maltintas/casmi-mogoltavuk-e2rows-all` | our Engine 2 similarity rows, replace megayak's | ours, train.parquet | ours | clean |
| `maltintas/casmi-mogoltavuk-glpn` | GLPN fold0/fold1 + `glpn_runner.py` | public kernels `hukumjailer/casmi26-glacier-posneg-fold0`/`-fold1` (script shipped in the dataset). Inputs: competition data, `dmitriigluzdov/casmi26-identity-disjoint-validation-folds`, `-natural-product-knowledge-table`, `ahmedberatozer/casmi26-glacier`/`-iceberg`, RDKit wheel; starts from the ms-pred GLACIER weights below | public kernel output (Apache 2.0, Kaggle default for public notebooks) | clean |
| `ahmedberatozer/casmi26-glacier`, `-iceberg` | ms-pred GLACIER / ICEBERG 2.1 inference packages | official ms-pred weights trained on MassSpecGym (no NIST) | MIT | clean (allowed by host ruling, pub514 audit) |
| `jnliang/casmi26-scorer-v7-crossphys`, `-v7-xinst`, `-v9-fwdfrag`, `-v10-fwdfrag`, `-v11-isomercross` | the four e160 neural scorers (+ V7 XINST) | public (`jnliang/casmi26-scorers-training-code`), train.parquet only, held-out TimNP-CV-500 list published | CC0 | clean |
| `sanpier/casmi-spectrum-model-v1` | contrastive spectrum-fingerprint transformer | training kit public, competition train only | Apache 2.0 code | clean |
| kernel `popwenman/casmi26-scorer-train-v80` | retrained neural scorer (kernel output) | the kernel itself is the training code | kernel output | clean |
| `dmitriigluzdov/casmi26-fold-safe-fpnet` | FPNet without fold 0 and the panel | public | competition terms / Apache 2.0 | clean |
| `taeyangg4/casmi26-fr3to25-clean` | FRNet weights | competition train; negatives from public databases | CC BY-NC-SA | allowed (non-commercial data accepted, host 750330) |
| `ishankarnick/casmi26-vt0`, `-vtlp`, `-vtpid` | virtual NP tier (47.7M derivatives of the v2 pool), its learned prior and pid | `ishankarnick/casmi26-vt-training-code`; built from the pool only, no NIST | CC BY-NC-SA | clean |
| `ishankarnick/casmi-scorer-x1full` | spectrum-structure scorer | bgunshui's public training notebook (same architecture and code) | CC BY-NC-SA | clean |
| `bgunshui/casmi26-scorer-v2-model` | scorer weights | trained with the public kit `sanpier/casmi-spectrum-model-v1` on train.parquet only (`config_used.json`: `external_paths: []`, seed and schedule shipped) | not stated (pretrained-model carve-out) | clean: reproducible from the public kit and the shipped config |
| `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` | frozen 0.465 core assets | see the pub514 and pub517 audits | various | as audited; `rank_train.npz` (prvsiyan) was **partial** on 12-03 |
| `dmitriigluzdov/casmi26-pubchem-popularity-prior`, `-natural-product-knowledge-table`, `-natural-product-panel-benchmark` | PubChem / LOTUS / COCONUT / NPAtlas tables | public sources | source licences (NC allowed) | clean |
| `taeyangg4/casmi26-extlib-gnps-full`, `samartalwar/casmi-2026-spectral-library-massbankharmonized` | external spectral libraries | public | per-record | clean: NIST rows filtered at load |
| `metric/rdkit-2026-3-3-wheel` | the metric's RDKit | - | BSD | clean |

Not in pub531pg by design: `sanpier/catalogue-experiment-saner` (removed), v66ag `analog_ranker3.txt` (replaced),
`cosmorin/casmi26-neon-3neural-scorers` (weights CC0, but training data and code unpublished; benchmarks name
external GNPS sets, so NIST-freeness cannot be shown).

## Open items before the final pick
1. ~~`bgunshui/casmi26-scorer-v2-model` licence~~: closed 12-11 (public kit, train.parquet only, config shipped).
2. `rank_train.npz` (prvsiyan): **confirmed in use**. The frozen core's Engine 2 order is
   `blend_scores(S['pv'], S['ours'], 0.88)` (prvsiyan's ranker fit on this file, plus a 1e-6 pv tie-break). The clean
   arm pub531pgw (our ranker only, `scripts/build_wpv0_arm.py`) scored **0.463** vs 0.524 on 2026-12-11, so the prize
   pick keeps it and discloses it in the write-up (builder public; two FP-logit caches without a bound producer).
3. ~~GLPN source kernel licence~~: closed 12-11 (public kernels, permitted inputs only).

## Code licence
All notebook code from public kernels is used under their stated licences. Our own code (`src/casmi`, `scripts/`,
`kaggle/`) can be released under MIT. Third-party notebook code copied verbatim into the kernel (sanpier, jnliang,
koushikrudra, kozykappa and others) must keep its own licence; the 11-21 report notes that the MIT carve-out does
not cover third-party code, so the write-up has to list it.
