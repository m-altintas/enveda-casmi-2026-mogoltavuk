# Enveda CASMI 2026 (team MogolTavuk)

Our work on the Kaggle competition
[Enveda CASMI 2026: Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
(October to December 2026, 7,424 teams). The task: given 1 to 16 MS/MS spectra of an unknown
molecule, return up to 25 ranked candidate structures. Scoring is MRR@25 on the InChIKey connectivity
block after tautomer canonicalisation.

**Result:** public 0.532, private 0.370, rank 1584. No medal. The post-mortem
([`docs/reports/2026-12-15-post-mortem.md`](docs/reports/2026-12-15-post-mortem.md)) explains why, and
compares our approach with the top solutions.

## Approach

### Phase 1: own pipeline (11-19 to 11-29, public 0.298 → 0.390, private 0.260 → 0.347)

```
spectra ──► precursor mass + adduct ──► candidates (PubChem tiers, COCONUT, library hits)
                                              │
     library cosine / entropy similarity ─────┤
     spectrum model: fingerprint + embedding ─┤  features per candidate
     analog support (similar train spectra) ──┤
     FPNet (retrained), DreaMS analogs ───────┤
                                              ▼
                              LightGBM LambdaRank (seed bag)
                                              │
                          fragment rerank of the top 50 (bond cuts)
                                              │
                           RRF fusion with Engine 2 (ported) ──► top 25
```

- **Candidates** (`candidates.py`, `pubchem.py`): mass window by adduct, PubChem capped by documentation
  tier, COCONUT, library structures.
- **Spectrum models** (`contrastive.py`, `fpmodel.py`, `multifp.py`, `abo/`): a dual-head network
  (fingerprint BCE + InfoNCE embedding) trained on a 6,921-bit multi-fingerprint target, with
  same-formula negatives from an isomer bank; a ported FPNet transformer retrained on our splits.
- **Evidence features**: library search (`library_search.py`), spectral entropy (`entropy*.py`), analog
  support (`analogs.py`), fragment explanation (`fragments.py`, `forward.py`).
- **Ranker** (`ranker.py`, `docweight.py`): LightGBM LambdaRank, 5-seed bag, trained on S1/S2 views
  plus simulated-novelty molecules.
- **Validation** (`splits.py`, `specval.py`, `calibration.py`): structure-grouped holdout, two
  scenarios (S1: the structure has library spectra; S2: all spectra of the answer removed), and a CV
  reweighted to the leaderboard by documentation level.

### Phase 2: public notebook stack (12-01 to 12-14, public 0.514 → 0.532, private 0.365 → 0.371)

We switched the base to the strongest public notebooks and worked on arms on top of them: our own
Engine 2 training rows and analog ranker (for a prize-eligible variant), a learned isomer ranker (D3),
GLACIER all-adduct scoring on ICE-blind lists (GLPN), and two rank-1 swap rules (C2X, C2P). The kernel
cells are in `kaggle/`, the builders in `scripts/build_*_arm.py`, and the provenance audit in
`docs/reports/2026-12-11-prize-provenance-pub531pg.md`.

The switch gained 0.12 on the public board and 0.018 on the private one. The post-mortem gives the
numbers.

## Repository layout

| Path | Contents |
|---|---|
| `src/casmi/` | library code: data, candidates, models, features, ranker, evaluation, submission |
| `src/casmi/engine2/` | port of the public Engine 2 core (Apache-2.0, see its NOTICE) |
| `scripts/` | training, CV, diagnostics and Kaggle arm builders |
| `kaggle/` | kernel entry points and cells |
| `tests/` | pytest suite |
| `docs/research/` | literature review, public notebook analyses, gap plans |
| `docs/plans/`, `docs/reports/` | experiment plans and reports, post-mortem |
| `results/` | CV tables, calibration fits, public/private scores of every submission |

Branches: one `exp/<method>` branch per experiment, kept when it failed; `main` holds what improved
the leaderboard. Tags `sub/<date>-<slug>` mark submitted versions.

## Setup

```bash
conda env create -f environment.yml && conda activate casmi-2026
pip install -e . && pytest
kaggle competitions download enveda-CASMI26-molecule-id-mass-spectra -p data/raw
```

Data, model weights and copies of public notebooks are not in the repository.

## License

MIT, see [LICENSE](LICENSE). Ported code keeps its own licence: `src/casmi/engine2/` is Apache-2.0
(see its NOTICE).
