#!/usr/bin/env bash
# Run on the pod inside /workspace/casmi (the unpacked bundle). Assumes a RunPod PyTorch template
# (CUDA build of torch already installed). Installs the few extra packages and checks the GPU.
# casmi declares Python >= 3.12 while the templates ship 3.11, so it is used via PYTHONPATH
# instead of being pip-installed.
set -euo pipefail
cd "$(dirname "$0")/../.."

pip install -q --upgrade pip
pip install -q pandas pyarrow rdkit scipy

grep -q 'PYTHONPATH=.*casmi/src' ~/.bashrc || echo "export PYTHONPATH=$PWD/src:\${PYTHONPATH:-}" >> ~/.bashrc
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

python - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
import casmi.peakformer, casmi.contrastive  # noqa: F401
print("casmi imports ok")
EOF
command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux >/dev/null)
echo "pod ready. Example:"
echo "  tmux new -s casmi"
echo "  python scripts/train_contrastive.py --arch transformer --name peakformer_v1 --epochs 6 --batch 1024 --save-every"
