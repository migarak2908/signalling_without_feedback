"""Saving helpers (NumPy / JSON, outside jit)."""

import json
import os
import time

import numpy as np


def make_run_dir(root, name=None):
    """Create root/<name or timestamp> and return its path."""
    name = name or time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(root, name)
    os.makedirs(path, exist_ok=True)
    return path


def _to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(_to_jsonable(obj), f, indent=2)


def save_npz(path, **arrays):
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in arrays.items()})
