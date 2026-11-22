#!/usr/bin/env bash
# Build build/runpod_bundle/: the committed code (git archive HEAD) plus the data files that
# spectrum-model training needs. train.parquet is replaced by a slim copy with only the metadata
# columns (no peak arrays; peaks come from data/interim/peaks_*.npy). Run from the repo root in
# the casmi-2026 env.
set -euo pipefail

OUT=build/runpod_bundle
rm -rf "$OUT"
mkdir -p "$OUT/data/raw" "$OUT/data/interim" "$OUT/data/splits"

git archive HEAD | tar -x -C "$OUT"

python - <<'EOF'
import pyarrow.parquet as pq
from casmi.data import META_COLUMNS
cols = list(dict.fromkeys(META_COLUMNS + ["collision_energy_ev", "instrument_type"]))
pq.write_table(pq.read_table("data/raw/train.parquet", columns=cols), "build/runpod_bundle/data/raw/train.parquet")
EOF

for f in peaks_mz.npy peaks_int.npy train_fp.npy train_fp_keys.parquet structure_mass.parquet canonical_ik14.parquet; do
  cp "data/interim/$f" "$OUT/data/interim/"
done
cp data/splits/*.npz "$OUT/data/splits/"

du -sh "$OUT"
echo "bundle ready: $OUT"
