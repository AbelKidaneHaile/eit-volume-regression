"""
config_loader.py
================
Loads all JSON configuration files and exposes typed constants used across
the rest of the project.  Import this module first in any other src file.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Any

# ---------------------------------------------------------------------------
# Locate config directory relative to this file
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent.parent          # project root
_CFG  = _ROOT / "config"


def _load(filename: str) -> Any:
    with open(_CFG / filename) as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Raw JSON blobs
# ---------------------------------------------------------------------------
_settings   = _load("settings.json")
_cv_json    = _load("class_volumes.json")
_colors_raw = _load("colors.json")
_exp_raw    = _load("experiments.json")

# ---------------------------------------------------------------------------
# Training / experiment hyper-parameters
# ---------------------------------------------------------------------------
RANDOM_STATE: int                  = _settings["random_state"]
N_CLASSES: int                     = _settings["n_classes"]
N_ROWS_PER_CLASS: int              = _settings["n_rows_per_class"]
TEST_SIZE: float                   = _settings["test_size"]
VAL_SIZE_FROM_TEMP: float          = _settings["val_size_from_temp"]
CV_FOLDS: int                      = _settings["cv_folds"]
N_RANDOM_SEARCH_ITER_TREE: int     = _settings["n_random_search_iter_tree"]
N_RANDOM_SEARCH_ITER_MLP: int      = _settings["n_random_search_iter_mlp"]
PERMUTATION_IMPORTANCE_REPEATS: int = _settings["permutation_importance_repeats"]
TOP_N_FEATURES: int                = _settings["top_n_features"]
COMPUTE_PERMUTATION_IMPORTANCE: bool = _settings["compute_permutation_importance"]
MLP_MAX_EPOCHS_DEFAULT: int        = _settings["mlp_max_epochs_default"]
MLP_EARLY_STOPPING_PATIENCE_DEFAULT: int = _settings["mlp_early_stopping_patience_default"]
FAIR_N_FEATURES: int               = _settings["fair_n_features"]
PCA_COMPONENTS_LIST: List[int]     = _settings["pca_components_list"]
LDA_COMPONENTS_LIST: List[int]     = _settings["lda_components_list"]
N_RANDOM_SUBSET_REPEATS: int       = _settings["n_random_subset_repeats"]
DEEP_COMPARISON_DIR: str           = _settings["deep_comparison_dir"]

# ---------------------------------------------------------------------------
# Class / volume mappings
# ---------------------------------------------------------------------------
class_volumes: Dict[int, float] = {
    int(k): float(v) for k, v in _cv_json["class_volumes"].items()
}
volume_to_class: Dict[float, int] = {
    float(v): int(k) for k, v in class_volumes.items()
}
SORTED_CLASSES: List[int]  = sorted(class_volumes.keys())
SORTED_VOLUMES: List[float] = [class_volumes[c] for c in SORTED_CLASSES]

# ---------------------------------------------------------------------------
# Colour palettes
# ---------------------------------------------------------------------------
EXCITATION_COLORS: Dict[str, str]    = _colors_raw["excitation_colors"]
FEATURE_SPACE_COLORS: Dict[str, str] = _colors_raw["feature_space_colors"]

# ---------------------------------------------------------------------------
# Experiment definitions (only enabled ones exposed as EXPERIMENTS list)
# ---------------------------------------------------------------------------
EXPERIMENTS: List[Dict[str, Any]] = [
    exp for exp in _exp_raw if exp.get("enabled", True)
]

# ---------------------------------------------------------------------------
# tqdm style helpers (not JSON-driven — purely cosmetic)
# ---------------------------------------------------------------------------
TQDM_STYLE    = dict(dynamic_ncols=True, smoothing=0.05, mininterval=0.5, ascii=False, colour="cyan")
EXPERIMENT_BAR = dict(TQDM_STYLE, colour="green")
SECTION_BAR    = dict(TQDM_STYLE, colour="cyan")
MODEL_BAR      = dict(TQDM_STYLE, colour="yellow")
TRAIN_BAR      = dict(TQDM_STYLE, colour="magenta")
