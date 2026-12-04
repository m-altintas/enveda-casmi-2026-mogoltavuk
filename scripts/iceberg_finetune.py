"""Run an ms-pred ICEBERG training script, starting from pretrained weights (run in casmi-2026-iceberg).

ms-pred resumes from its own last.ckpt but has no option to start a new run from another checkpoint.
This wraps pytorch_lightning.Trainer.fit: before the first fit, the state_dict of ICEBERG_INIT_CKPT is
loaded into the freshly built model (strict; the training arguments must reproduce the checkpoint's
architecture). The script and its arguments are passed through unchanged, e.g.

    ICEBERG_INIT_CKPT=models/iceberg_msg/gen/best.ckpt python scripts/iceberg_finetune.py \
        ref/ms-pred/src/ms_pred/iceberg/train_gen.py --dataset-name e180_hna_30k ...
"""

import logging
import os
import runpy
import sys

import pytorch_lightning as pl
import torch

_fit = pl.Trainer.fit


def _fit_from_init(self, model, *args, **kwargs):
    path = os.environ.get("ICEBERG_INIT_CKPT")
    if path and not getattr(model, "_init_loaded", False):
        state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict(state, strict=True)
        model._init_loaded = True
        logging.info("initialised %s from %s (%d tensors)", type(model).__name__, path, len(state))
    return _fit(self, model, *args, **kwargs)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if not os.environ.get("ICEBERG_INIT_CKPT"):
        raise SystemExit("ICEBERG_INIT_CKPT is not set")
    pl.Trainer.fit = _fit_from_init
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
