"""
separability.py
===============
LDA-based class separability analysis.

    compute_lda_separability(...)
        For each requested k, fits LDA and reports:
          - 5-fold CV classification accuracy (the primary objective metric)
          - sum of explained discriminant variance ratios

    plot_lda_2d_scatter(...)
        Fits LDA with 2 components and saves a scatter coloured by class.
"""

import os
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config_loader import RANDOM_STATE


# ---------------------------------------------------------------------------
# Separability table
# ---------------------------------------------------------------------------

def compute_lda_separability(
    X: np.ndarray,
    y_class: np.ndarray,
    n_components_list: List[int],
    experiment_name: str,
    plot_dir: str,
    report_dir: str,
) -> pd.DataFrame:
    """
    Compute LDA separability metrics for each k in *n_components_list*.

    LDA components are capped at ``min(k, n_classes-1, n_features)``
    to avoid sklearn errors; duplicate effective-k values are skipped.

    Parameters
    ----------
    X, y_class       : training data (fit only on train split)
    n_components_list: requested k values
    experiment_name  : used for CSV filename and row labels
    plot_dir         : unused here, reserved for future scatter plots
    report_dir       : where ``lda_separability.csv`` is written

    Returns
    -------
    pd.DataFrame with columns:
        experiment, n_lda_components_requested, n_lda_components_actual,
        capped, cv_lda_classification_accuracy_mean,
        cv_lda_classification_accuracy_std,
        lda_explained_variance_ratio_sum
    """
    n_classes  = len(np.unique(y_class))
    max_lda_k  = min(n_classes - 1, X.shape[1])
    scaler     = StandardScaler()
    X_scaled   = scaler.fit_transform(X)

    rows = []
    seen_k: set[int] = set()

    for n_comp in n_components_list:
        actual_k = min(n_comp, max_lda_k)
        if actual_k in seen_k:
            continue
        seen_k.add(actual_k)

        # Explained variance on full training set
        lda_full = LinearDiscriminantAnalysis(n_components=actual_k)
        lda_full.fit(X_scaled, y_class)
        explained_var = (
            float(np.sum(lda_full.explained_variance_ratio_))
            if hasattr(lda_full, "explained_variance_ratio_")
            else float("nan")
        )

        # 5-fold CV classification accuracy
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        pipe = Pipeline([
            ("sc",      StandardScaler()),
            ("lda_clf", LinearDiscriminantAnalysis(n_components=actual_k)),
        ])
        scores = cross_val_score(pipe, X, y_class, cv=cv, scoring="accuracy")

        rows.append({
            "experiment":                          experiment_name,
            "n_lda_components_requested":          int(n_comp),
            "n_lda_components_actual":             int(actual_k),
            "capped":                              actual_k < n_comp,
            "cv_lda_classification_accuracy_mean": float(np.mean(scores)),
            "cv_lda_classification_accuracy_std":  float(np.std(scores)),
            "lda_explained_variance_ratio_sum":    explained_var,
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(report_dir, "lda_separability.csv"), index=False)
    return df


# ---------------------------------------------------------------------------
# 2D scatter visualisation
# ---------------------------------------------------------------------------

def plot_lda_2d_scatter(
    X: np.ndarray,
    y_class: np.ndarray,
    experiment_name: str,
    plot_dir: str,
    color=None,
) -> np.ndarray:
    """
    Fit LDA with 2 components and save a scatter plot coloured by class.

    Returns the explained variance ratio array (shape (2,)).
    """
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    lda      = LinearDiscriminantAnalysis(n_components=2)
    X_lda    = lda.fit_transform(X_scaled, y_class)

    plt.figure(figsize=(9, 7))
    scatter = plt.scatter(
        X_lda[:, 0], X_lda[:, 1],
        c=y_class, cmap="tab20", alpha=0.7, s=18, linewidths=0,
    )
    plt.colorbar(scatter, label="Class (inflation level)")
    plt.xlabel("LDA Component 1")
    plt.ylabel("LDA Component 2")
    plt.title(f"LDA 2D Scatter — {experiment_name}")
    plt.tight_layout()
    plt.savefig(
        os.path.join(plot_dir, f"lda_2d_scatter_{experiment_name}.png"), dpi=200
    )
    plt.close()

    if hasattr(lda, "explained_variance_ratio_"):
        return lda.explained_variance_ratio_
    return np.array([float("nan"), float("nan")])
