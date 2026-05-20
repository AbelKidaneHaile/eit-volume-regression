"""
utils.py
========
Cross-cutting utilities: reproducibility seeding, filesystem helpers,
JSON serialisation with numpy-safe types, and a tqdm-aware logger.
"""

import json
import os
import random
from typing import Any, Dict

import numpy as np
from tqdm.auto import tqdm

# Optional heavy deps — tolerate absence gracefully
try:
    import torch
    _TORCH = True
except ImportError:
    _TORCH = False


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def log(msg: str) -> None:
    """Write a message through tqdm so it doesn't disrupt progress bars."""
    tqdm.write(msg)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    """Set random seeds for Python, NumPy, and (if available) PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    if _TORCH:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: str) -> str:
    """Create *path* (and parents) if it does not exist; return *path*."""
    os.makedirs(path, exist_ok=True)
    return path


def make_output_dirs(output_dir: str) -> Dict[str, str]:
    """
    Create the standard subdirectory tree for one experiment and return
    a dict mapping logical names to absolute paths.
    """
    dirs = {
        "root":               ensure_dir(output_dir),
        "models":             ensure_dir(os.path.join(output_dir, "models")),
        "reports":            ensure_dir(os.path.join(output_dir, "reports")),
        "plots":              ensure_dir(os.path.join(output_dir, "plots")),
        "splits":             ensure_dir(os.path.join(output_dir, "dataset_splits")),
        "comparison_reports": ensure_dir(os.path.join(output_dir, "reports", "comparison")),
        "comparison_plots":   ensure_dir(os.path.join(output_dir, "plots", "comparison")),
    }
    return dirs


# ---------------------------------------------------------------------------
# JSON serialisation
# ---------------------------------------------------------------------------

def _numpy_safe(obj: Any) -> Any:
    """Convert numpy scalars / arrays to native Python types for JSON."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def save_json(data: Dict[str, Any], path: str) -> None:
    """Serialise *data* to *path*, handling numpy types transparently."""
    with open(path, "w") as fh:
        json.dump(data, fh, indent=4, default=_numpy_safe)
