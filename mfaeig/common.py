"""Shared setup: thread cap, GPU memory cap, seeds, JSON output. Import before torch elsewhere."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import json, random
import numpy as np
import torch

ROOT = os.environ.get("MFAEIG_ROOT", ".")
_SETUP = False


def setup(frac=0.45, threads=4):
    global _SETUP
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        if not _SETUP:
            torch.cuda.set_per_process_memory_fraction(frac, 0)
        _SETUP = True
        return torch.device("cuda")
    return torch.device("cpu")


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)
