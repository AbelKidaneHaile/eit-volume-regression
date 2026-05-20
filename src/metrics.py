"""
metrics.py
==========
Metric computation helpers for regression evaluation.

    regression_metrics(y_true, y_pred) -> dict
        Full suite of scalar regression metrics.

    per_class_metrics(y_true, y_pred, y_class) -> DataFrame
        Per inflation-level breakdown.
"""

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    explained_variance_score,
    max_error,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

from src.config_loader import class_volumes


# ---------------------------------------------------------------------------
# Scalar metrics
# ---------------------------------------------------------------------------

def regression_metrics(y_true, y_pred) -> Dict[str, float]:
    """
    Compute a comprehensive set of regression metrics.

    Parameters
    ----------
    y_true, y_pred : array-like

    Returns
    -------
    dict with keys: MAE, RMSE, R2, ExplainedVariance, MedianAE, MaxError,
    MAPE_percent, SMAPE_percent, ErrorMean, ErrorStd,
    ErrorP50Abs, ErrorP75Abs, ErrorP90Abs, ErrorP95Abs, n_samples.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residuals = y_true - y_pred
    abs_err   = np.abs(residuals)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    nonzero = y_true != 0
    mape = float(
        np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100
    ) if np.any(nonzero) else float("nan")

    denom = np.maximum(np.abs(y_true) + np.abs(y_pred), 1e-12)
    smape = float(np.mean(2.0 * np.abs(y_pred - y_true) / denom) * 100)

    return {
        "MAE":              float(mean_absolute_error(y_true, y_pred)),
        "RMSE":             rmse,
        "R2":               float(r2_score(y_true, y_pred)),
        "ExplainedVariance": float(explained_variance_score(y_true, y_pred)),
        "MedianAE":         float(median_absolute_error(y_true, y_pred)),
        "MaxError":         float(max_error(y_true, y_pred)),
        "MAPE_percent":     mape,
        "SMAPE_percent":    smape,
        "ErrorMean":        float(np.mean(residuals)),
        "ErrorStd":         float(np.std(residuals)),
        "ErrorP50Abs":      float(np.percentile(abs_err, 50)),
        "ErrorP75Abs":      float(np.percentile(abs_err, 75)),
        "ErrorP90Abs":      float(np.percentile(abs_err, 90)),
        "ErrorP95Abs":      float(np.percentile(abs_err, 95)),
        "n_samples":        int(len(y_true)),
    }


# ---------------------------------------------------------------------------
# Per-class breakdown
# ---------------------------------------------------------------------------

def per_class_metrics(y_true, y_pred, y_class) -> pd.DataFrame:
    """
    Compute ``regression_metrics`` for each class independently.

    Parameters
    ----------
    y_true, y_pred : array-like of float
    y_class        : array-like of int  (class indices 0–16)

    Returns
    -------
    pd.DataFrame with one row per class, sorted by class index.
    """
    rows = []
    for c in sorted(np.unique(y_class)):
        mask = y_class == c
        m = regression_metrics(y_true[mask], y_pred[mask])
        m["class"]              = int(c)
        m["true_nominal_volume"] = float(class_volumes[int(c)])
        m["n_samples"]          = int(np.sum(mask))
        rows.append(m)
    return pd.DataFrame(rows)
