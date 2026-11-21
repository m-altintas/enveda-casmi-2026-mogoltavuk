# Prize eligibility: licences, external data, reproducibility

Date: 2026-11-21. Sources were read on Kaggle on this date: competition Rules (sections 2.5 Winner
License, 2.6 External Data and Tools), the pinned host posts "Welcome to CASMI 2026!" (741359) and
"Clarification regarding permitted external data sources" (750330), and the newer threads 759916,
760376, 760397 and 760683.

## What the rules say

- **Winner licence: Open Source, MIT** (rules 2.6 "Winner License Type"). The winning submission and
  the source code that generates it must be under an OSI licence that does not limit commercial use.
- **Carve-out for inputs** (rules 2.5.a): when input data or pretrained models with an incompatible
  licence are used, the winner does not have to open-license that data or those models. The carve-out
  covers data and models only. It does not cover third-party code.
- **Non-commercial data is allowed** (host, 750330, mirrored in an edit to 741359 dated 17 Oct 2026):
  open-source external data with non-commercial provisions (e.g. CC BY-NC) is accepted. Data that is
  not open source, not freely available to all, or proprietary stays forbidden.
- **NIST is forbidden**, including derivatives such as model weights (750330).
- **Reproducibility** (741359): the host reserves the right to disqualify a submission that "can't be
  reproduced with allowed data and tools". The winner must provide a methodology write-up and a code
  repository that reproduces the result (rules 2.5.b).
- **COCONUT is allowed** (host reply in 759916). Any prohibited sub-collection would have to be excluded.
- **Open questions with no host answer yet:** reproducibility of the shared FPNet weights and
  DreaMS (760397), three public external spectral libraries (760376), FP models and ranker features
  that most public notebooks above 0.46 use (comment in 750330), and which competition materials may
  be sent to hosted AI assistants such as Claude Code (760683).

## Our current submission (LB 0.317)

| Component | Origin | Status |
|---|---|---|
| `src/casmi`, kernel scripts | ours | can be MIT-licensed |
| `fpdual_v1`, rankers | trained by us on `train.parquet` with our code | reproducible from our repo |
| `dmitriigluzdov/casmi26-pubchem-popularity-prior` | PubChem tier (NLM, via a public Kaggle dataset), LOTUS (CC BY 4.0), COCONUT (CC BY 4.0), NPAtlas (CC BY-NC 4.0) | allowed under 750330; this is input data |
| `metric/rdkit-2026-3-3-wheel` | the metric's own RDKit (BSD) | fine |

As far as we can verify, the current pipeline is eligible. The popularity prior's ATTRIBUTION.md
says its files fall under their source licences (non-commercial, with attribution), which 750330
allows. Our code reads no depositor flags (`grep -i depositor|nist` over `src`, `kaggle`, `scripts`
finds nothing); the features are `lsid`, `lpmid` and NP membership bits only. Credit LOTUS, COCONUT,
NPAtlas and the tier's author in the final write-up.

## Risks of reusing the public 0.465 lineage

1. **Code.** The public asset bundles are CC BY-NC-SA. Copying their code into our solution is
   incompatible with the MIT obligation, because the carve-out covers data and models, not code.
   Reimplement ideas instead of copying code.
2. **Weights.** The shared FPNet / FP-model weights cannot be retrained bit-for-bit (authors' own
   READMEs), and the host has not ruled on them. Retraining with our own code on allowed data avoids
   this.
3. **NIST contamination.** The public GNPS external libraries contain GNPS-NIST14-MATCHES records,
   and some MassBank-derived sets are relabelled "CC0" despite mixed per-record licences. Any
   external library we build must drop NIST-derived records and keep per-record licences.
4. **Hosted AI assistants (760683).** Unanswered. We send competition data excerpts to Claude Code
   during development. Watch this thread; the answer may affect how we document our workflow.

## Rules for us from here

- Use ideas from public notebooks freely; reimplement, never paste their code.
- External data: open source (NC allowed), no NIST, no NIST derivatives, record provenance in the repo.
- Pretrained weights: only with public training code and data (e.g. MIT/Apache MassSpecGym
  checkpoints); prefer retraining ourselves.
- Keep a reproduction path for every final-submission artefact (script + data source).
