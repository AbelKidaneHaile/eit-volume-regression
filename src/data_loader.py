"""
data_loader.py
==============
Handles loading raw EIT CSV data from disk and producing stratified
train / validation / test splits.

Each class folder is expected to contain a file named ``channel_c.csv``
with no header row; rows are measurement samples and columns are EIT channels.
"""

import os
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config_loader import (
    N_CLASSES,
    N_ROWS_PER_CLASS,
    TEST_SIZE,
    VAL_SIZE_FROM_TEMP,
    RANDOM_STATE,
    class_volumes,
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_eit_dataset(dataset_folder: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load all class CSVs from *dataset_folder* and return:

        X         : float64 array, shape (n_samples, n_features)
        y_volume  : float64 array, shape (n_samples,) — nominal volume in cm³
        y_class   : int array,     shape (n_samples,) — integer class index 0–16
    """
    df_list: list[pd.DataFrame] = []
    y_class_list: list[int] = []

    for class_id in range(N_CLASSES):
        file_path = os.path.join(dataset_folder, f"Class_{class_id}", "channel_c.csv")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Missing expected file: {file_path}")

        df = pd.read_csv(file_path, header=None)
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        n_take = min(N_ROWS_PER_CLASS, len(df))
        df = df.iloc[:n_take]

        if len(df) == 0:
            raise ValueError(
                f"No valid rows found for class {class_id} in: {file_path}"
            )

        df_list.append(df)
        y_class_list.extend([class_id] * len(df))

    X = pd.concat(df_list, axis=0).to_numpy(dtype=np.float64)
    y_class = np.asarray(y_class_list, dtype=int)
    y_volume = np.asarray(
        [class_volumes[int(c)] for c in y_class], dtype=np.float64
    )
    return X, y_volume, y_class


def make_splits(
    X: np.ndarray,
    y_volume: np.ndarray,
    y_class: np.ndarray,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray,   # X_train, X_val, X_test
    np.ndarray, np.ndarray, np.ndarray,   # y_train, y_val, y_test
    np.ndarray, np.ndarray, np.ndarray,   # yc_train, yc_val, yc_test
]:
    """
    Produce stratified train / validation / test splits.

    Split proportions are controlled by ``TEST_SIZE`` and
    ``VAL_SIZE_FROM_TEMP`` in ``config/settings.json``.

    Returns
    -------
    X_train, X_val, X_test,
    y_train, y_val, y_test,
    yc_train, yc_val, yc_test
    """
    X_temp, X_test, y_temp, y_test, yc_temp, yc_test = train_test_split(
        X, y_volume, y_class,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_class,
    )
    X_train, X_val, y_train, y_val, yc_train, yc_val = train_test_split(
        X_temp, y_temp, yc_temp,
        test_size=VAL_SIZE_FROM_TEMP,
        random_state=RANDOM_STATE,
        stratify=yc_temp,
    )
    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        yc_train, yc_val, yc_test,
    )
