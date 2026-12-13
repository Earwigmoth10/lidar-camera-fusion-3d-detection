"""Seeding and hardware/software reporting (torch is optional)."""
from __future__ import annotations
import os, platform, random, sys
import numpy as np


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def seed_worker(worker_id: int) -> None:
    """DataLoader worker_init_fn: gives every worker a distinct but reproducible NumPy seed."""
    try:
        import torch
        seed = torch.initial_seed() % 2**32
    except ImportError:
        seed = worker_id
    np.random.seed(seed)
    random.seed(seed)


def hardware_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "numpy": np.__version__}
    try:
        import torch
        info.update(torch=torch.__version__, cuda_available=torch.cuda.is_available())
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 1e9, 2), cuda=torch.version.cuda)
    except ImportError:
        info["torch"] = None
    return info
