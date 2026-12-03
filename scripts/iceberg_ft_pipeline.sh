#!/usr/bin/env bash
# ICEBERG fine-tuning on a dataset built by scripts/build_iceberg_dataset.py (MAGMa labels already in
# <dataset>/magma_outputs), starting from the MassSpecGym weights in models/iceberg_msg. Mirrors ms-pred's
# run_scripts/iceberg/msg_all steps 06-09 with init weights. Run in casmi-2026-iceberg from ref/ms-pred, with
# the dataset linked as data/spec_datasets/$DS (splits/split.tsv inside).
#
#   DS=e180_hna_30k EPOCHS_GEN=10 EPOCHS_INT=5 bash ../../scripts/iceberg_ft_pipeline.sh
set -euo pipefail

DS=${DS:?dataset name under data/spec_datasets}
MODELS=${MODELS:-../../models/iceberg_msg}
ISOMAP=${ISOMAP:-../../data/iceberg_ft/pool_isomers.hdf5}
EPOCHS_GEN=${EPOCHS_GEN:-10}
EPOCHS_INT=${EPOCHS_INT:-5}
WORKERS=${WORKERS:-8}
BATCH=${BATCH:-32}
DEBUG=${DEBUG:-}          # set to --debug for a smoke run
LR_GEN=${LR_GEN:-0.0002}  # fine-tuning: below the from-scratch 0.000996
LR_INT=${LR_INT:-0.0002}
OUT=results/ft_$DS
COND=(--supported-adducts '[M+H]+' '[M+Na]+' --supported-instruments Orbitrap QTOF)
DATA=data/spec_datasets/$DS

step() { echo "=== $(date +%T) $*"; }

# ms-pred under numpy 2: astype(np.integer) raises; use a concrete integer type (idempotent).
sed -i 's/x_np\.astype(np\.integer)/x_np.astype(np.int64)/' src/ms_pred/common/misc_utils.py
# Unknown (stepped) collision energies are 'nan'; nan != nan made their decoys unreachable in contrastive training.
sed -i 's/if float(collision_energy) == float(ce)$/if str(float(collision_energy)) == str(float(ce))/' \
  src/ms_pred/common/misc_utils.py
grep -q 'str(float(collision_energy)) == str(float(ce))' src/ms_pred/common/misc_utils.py
# Our data never shows some condition embeddings (Orbitrap, often [M+Na]+) in a batch; DDP must allow unused params.
sed -i "s/strategy='ddp',/strategy='ddp_find_unused_parameters_true',/" src/ms_pred/iceberg/train_contr_inten.py

if [ ! -f "$DATA/subformulae/no_subform.hdf5" ]; then
  step subformulae
  mkdir -p "$DATA/subformulae"
  python data_scripts/forms/01_assign_subformulae.py --data-dir "$DATA" --labels-file "$DATA/labels.tsv" \
    --use-all --output-dir-name no_subform.hdf5 --collision-source labels --num-workers "$WORKERS"
fi

GEN=$OUT/ckpt/gen/best.ckpt
if [ ! -f "$GEN" ]; then
step gen fine-tune
  ICEBERG_INIT_CKPT=$MODELS/gen/best.ckpt python ../../scripts/iceberg_finetune.py src/ms_pred/iceberg/train_gen.py \
    --gpu $DEBUG --seed 1 --num-workers "$WORKERS" --batch-size "$BATCH" --max-epochs "$EPOCHS_GEN" \
    --dataset-name "$DS" --split-name split.tsv --dataset-labels labels.tsv --magma-folder magma_outputs \
    --learning-rate "$LR_GEN" --lr-decay-rate 0.7214 --dropout 0.2 --mpnn-type GGNN --pe-embed-k 14 --pool-op avg \
    --set-layers 0 --hidden-size 512 --weight-decay 0.0 --layers 6 --root-encode gnn --encode-forms --embed-adduct \
    --embed-collision --embed-elem-group --embed-instrument --add-hs "${COND[@]}" --save-dir "$OUT"
fi

for nd in 0 "${NUM_DECOYS:-10}"; do
  step "gen predict, decoys $nd"
  # never --debug here: predict_gen then keeps 10 entries and val/test get no trees
  python src/ms_pred/iceberg/predict_gen.py --gpu --dataset-name "$DS" --dataset-labels labels.tsv \
    --split-name split.tsv --subset-datasets none --checkpoint-pth "$GEN" --batch-size "${PRED_BATCH:-96}" \
    --num-gpu-workers "${GPU_WORKERS:-4}" --num-cpu-workers "$WORKERS" --threshold 0.0 --max-nodes 100 --num-decoys "$nd" \
    --pubchem-map-path "$ISOMAP" --save-dir "$OUT/preds_train_100"
done

step intensity targets
python data_scripts/dag/add_dag_intens.py --pred-dag-path "$OUT/preds_train_100/tree_preds.hdf5" \
  --true-dag-path "$DATA/subformulae/no_subform.hdf5" --out-dag-path "$OUT/preds_train_100_inten.hdf5" \
  --num-workers "$WORKERS"

step contrastive intensity fine-tune
python src/ms_pred/iceberg/train_contr_inten.py --gpu $DEBUG --seed 1 --num-workers "$WORKERS" --batch-size "$BATCH" \
  --num-decoys 3 --num-decoy-h5s "${NUM_DECOYS:-10}" --max-epochs "$EPOCHS_INT" --dataset-name "$DS" --split-name split.tsv \
  --dataset-labels labels.tsv --magma-dag-folder "$OUT/preds_train_100_inten.hdf5" \
  --decoy-path "$OUT/preds_train_100/decoy_tree_preds/decoy_tree_preds.hdf5" \
  --train-checkpoint "$MODELS/inten_contr/best.ckpt" --learning-rate "$LR_INT" --lr-decay-rate 0.825 --contr-weight 1 \
  --dropout 0.1 --mpnn-type GGNN --pe-embed-k 0 --pool-op avg --hidden-size 256 --weight-decay 1e-7 --set-layers 0 \
  --frag-set-layers 3 --mlp-layers 1 --gnn-layers 4 --loss-fn cosine --root-encode gnn --include-unshifted-mz \
  --binned-targs --embed-adduct --embed-collision --embed-instrument --embed-elem-group --grad-accumulate 1 \
  --encode-forms --add-hs --sk-tau 0.05 --ppm-tol 20 "${COND[@]}" --save-dir "$OUT"
step done
