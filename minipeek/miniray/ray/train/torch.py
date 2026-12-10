"""miniray's ray.train.torch: TorchTrainer runs the loop like DataParallelTrainer (torch's process group is not set
up: workers are threads in one process). prepare_model and prepare_data_loader return what they are given, and
get_device is the CPU, or the GPU when torch sees one."""
from __future__ import annotations

from dataclasses import dataclass

from . import DataParallelTrainer


@dataclass
class TorchConfig:
    backend: str | None = None
    init_method: str = "env"
    timeout_s: int = 1800


class TorchTrainer(DataParallelTrainer):
    _name = "TorchTrainer"

    def __init__(self, train_loop_per_worker, *, train_loop_config=None, torch_config: TorchConfig | None = None, **kw):
        super().__init__(train_loop_per_worker, train_loop_config=train_loop_config, **kw)
        self.torch_config = torch_config or TorchConfig()


def prepare_model(model, *a, **kw):
    return model


def prepare_data_loader(loader, *a, **kw):
    return loader


def get_device():
    import torch as _t

    return _t.device("cuda" if _t.cuda.is_available() else "cpu")
