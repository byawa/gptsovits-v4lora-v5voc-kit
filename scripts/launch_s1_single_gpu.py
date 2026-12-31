import os
import runpy
import sys
import torch
import torch.distributed as dist
import pytorch_lightning as pl
from pytorch_lightning.strategies import DDPStrategy

# On Windows + PyTorch 2.11 + single GPU, Gloo DDP all_reduce crashes with 0xC0000005.
# Switching single-GPU DDPStrategy to "auto" (SingleDeviceStrategy) avoids Gloo without touching GPT-SoVITS source.
_orig_trainer = pl.Trainer
_orig_get_world_size = dist.get_world_size
_orig_get_rank = dist.get_rank


def _safe_get_world_size(group=None):
    if not dist.is_initialized():
        return 1
    return _orig_get_world_size(group)


def _safe_get_rank(group=None):
    if not dist.is_initialized():
        return 0
    return _orig_get_rank(group)


class _SingleGpuSafeTrainer(_orig_trainer):
    def __init__(self, *args, **kwargs):
        if (
            os.name == "nt"
            and torch.cuda.is_available()
            and torch.cuda.device_count() == 1
            and isinstance(kwargs.get("strategy"), DDPStrategy)
        ):
            kwargs["strategy"] = "auto"
            kwargs["devices"] = 1
        super().__init__(*args, **kwargs)


pl.Trainer = _SingleGpuSafeTrainer
dist.get_world_size = _safe_get_world_size
dist.get_rank = _safe_get_rank

if __name__ == "__main__":
    sys.argv = ["GPT_SoVITS/s1_train.py"] + sys.argv[1:]
    runpy.run_path("GPT_SoVITS/s1_train.py", run_name="__main__")
