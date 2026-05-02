# src/sentra/utils.py

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def ensure_dir(path: str | Path):
    Path(path).mkdir(parents=True, exist_ok=True)


def json_dump(obj, path: str | Path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(device: str):
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def stabilize_torch_runtime(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
