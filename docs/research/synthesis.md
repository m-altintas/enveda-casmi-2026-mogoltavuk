# Synthesis: public notebooks + literature (2026-11-19)

Sources: notebooks-A-top-lineage.md, notebooks-B-alternatives.md, notebooks-C-learned.md,
literature-review.md, references.md. Our own numbers: results/.

## What the public field looks like
- One lineage. Every strong public notebook embeds the same frozen 0.465 pipeline (base64,
  byte-identical) and adds overlays worth +0.001 to +0.006 each, up to ~0.496. One public
  molecule moved from rank 2 to 1 is worth ~0.004, so most overlays sit inside LB noise.
- No leak-free CV anywhere. Constants are tuned on ~124 public molecules; offline panels are
  in-sample and repeatedly mispredicted the board.
- Headline learned components often do not run (DreaMS overlay and dual encoder fall back
  silently). The only measured learned gain is sanpier's contrastive transformer with
  same-formula hard negatives, +0.007, ranks 2-25 only.
- Consistent rule from ~60 ablation arms: letting learned evidence move rank 1 loses
  0.02-0.11. Only a high-precision external-library hit (cos >= 0.80, >= 4 matched peaks,
  10 ppm) earned rank 1 (+0.006).
- Class 3 is barely addressed (analog tail +0.002, demo-only de novo).

## What the literature adds
- Ranking candidates by forward spectrum prediction beats fingerprint retrieval by a wide
  margin on MassSpecGym (top-1: GLACIER 70.0, ICEBERG 2.0 64.0 vs MIST 14.6, JESTR 15.1).
  MassSpecGym-trained weights are MIT and NIST-free (ms-pred); NIST-trained ones are not
  public. Limits: GLACIER is [M+H]+ only; MassSpecGym is Orbitrap/QTOF, two adducts.
- De novo is small even with the true formula (FRIGID 9% top-1, 12% top-10 on MassSpecGym;
  14%/25% on NPLIB1). Worth something for class 3 only because the alternative is 0.
- Formula/adduct errors were the main failure mode in past CASMI; offline formula tools exist
  (MIST-CF, msbuddy).

## Where we can be different
1. CV that predicts the board, per novelty class. Nobody has it; it decides which overlays
   are real.
2. Domain adaptation of the forward model (timsTOF, 10 adducts, enveda-180 + np-examples) used
   inside same-formula groups on ranks 2-25. Public notebooks use off-the-shelf weights and saw
   mixed results (-0.009 in one arm).
3. Class-mix-aware fusion: the public rankers train on class 1/2 mixes weighted 0.30/0.60;
   our probe says class 1 is ~17-21%.
4. A class-3 channel (analog generation + generate-then-rank) gated by predicted novelty.

## Compliance to verify ourselves before reuse
- ICEBERG/GLACIER checkpoint provenance (reports disagree: MassSpecGym per dataset README vs
  unknown). Check the MANIFEST and hashes against ms-pred releases.
- Drop the 117 GNPS-NIST14-MATCHES rows from any GNPS rebuild.
- DreaMS fine-tuned heads: training data undocumented.
