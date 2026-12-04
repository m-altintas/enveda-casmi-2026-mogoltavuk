#!/usr/bin/env bash
# Run on the pod from /workspace/casmi (repo scripts + ref/ms-pred, models, data synced by rsync).
# Recreates the local casmi-2026-iceberg env (torch 2.4.1+cu118, DGL 2.4.0 from conda dglteam) with micromamba,
# installs ms-pred editable, links the dataset into ms-pred and checks the GPU.
set -euo pipefail
cd /workspace/casmi
command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux bzip2 >/dev/null)
if [ ! -x /root/bin/micromamba ]; then
  mkdir -p /root/bin
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /root bin/micromamba
fi
export MAMBA_ROOT_PREFIX=/root/mamba
eval "$(/root/bin/micromamba shell hook -s bash)"
micromamba env list | grep -q '^ *iceberg ' || micromamba create -y -f scripts/runpod/iceberg_env.yml
micromamba activate iceberg
pip install -q -e ref/ms-pred --no-deps
mkdir -p ref/ms-pred/data/spec_datasets
ln -sfn /workspace/casmi/data/iceberg_ft/e180_hna_30k ref/ms-pred/data/spec_datasets/e180_hna_30k
python -c "import torch,dgl,ms_pred;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0),'dgl',dgl.__version__)"
