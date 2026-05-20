"""
trainer.py
==========
Core training loop for a single (feature_space × model) configuration.

``train_one_configuration`` runs a ``RandomizedSearchCV`` over the
supplied hyper-parameter grid, evaluates on validation and test sets,
saves artefacts, and returns a results dict.
"""

import os
import time
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from tqdm.auto import tqdm

from src.config_loader import CV_FOLDS, RANDOM_STATE, TRAIN_BAR
from src.metrics import per_class_metrics, regression_metrics
from src.pipeline_builder import make_feature_pipeline
from src.plots import (
    plot_error_by_class,
    plot_pred_vs_true,
    plot_residuals,
    plot_training_history,
)
from src.utils import ensure_dir, log, save_json


def train_one_configuration(
    experiment_name: str,
    feature_space: str,
    model_spec: Dict[str, Any],
    X_train, y_train, y_class_train,
    X_val,   y_val,   y_class_val,
    X_test,  y_test,  y_class_test,
    dirs: Dict[str, str],
    n_lda_components: int = 2,
    n_pca_components: int = 32,
    random_subset_seed: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """
    Train and evaluate one (feature_space, model) configuration.

    Parameters
    ----------
    experiment_name  : str
    feature_space    : e.g. "raw_voltage", "lda_2", "pca_32"
    model_spec       : dict from ``get_model_specs()``
    X_train … yc_test: pre-split data arrays
    dirs             : output directory mapping from ``make_output_dirs``
    n_lda_components : LDA k (ignored unless feature_space starts with "lda_")
    n_pca_components : PCA k (ignored unless feature_space starts with "pca_")
    random_subset_seed : seed for ``RandomSubsetSelector``

    Returns
    -------
    dict containing metrics, paths, best model, and test predictions.
    """
    model_key = model_spec["key"]
    run_key   = f"{feature_space}__{model_key}"
    log(f"Training {experiment_name}: {feature_space} + {model_key}")

    model_dir  = ensure_dir(os.path.join(dirs["models"],  run_key))
    report_dir = ensure_dir(os.path.join(dirs["reports"], run_key))
    plot_dir   = ensure_dir(os.path.join(dirs["plots"],   run_key))

    pipeline = make_feature_pipeline(
        feature_space,
        clone(model_spec["estimator"]),
        n_lda_components=n_lda_components,
        n_pca_components=n_pca_components,
        random_subset_seed=random_subset_seed,
    )

    cv_splits = list(
        StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        .split(X_train, y_class_train)
    )

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=model_spec["params"],
        n_iter=model_spec["n_iter"],
        scoring="neg_mean_absolute_error",
        cv=cv_splits,
        verbose=0,
        random_state=RANDOM_STATE,
        n_jobs=1 if model_key.startswith("mlp") else -1,
        refit=True,
        return_train_score=True,
        error_score=np.nan,
    )

    with tqdm(
        total=4,
        desc=f"{experiment_name} | {feature_space} | {model_key}",
        position=3,
        leave=False,
        **TRAIN_BAR,
    ) as bar:
        bar.set_postfix_str("hyperparameter search")
        t0 = time.time()
        search.fit(X_train, y_train)
        elapsed    = time.time() - t0
        best_model = search.best_estimator_
        bar.update(1)

        bar.set_postfix_str("saving model / results")
        joblib.dump(best_model, os.path.join(model_dir, "best_pipeline.joblib"))
        save_json(search.best_params_, os.path.join(report_dir, "best_params.json"))
        pd.DataFrame(search.cv_results_).to_csv(
            os.path.join(report_dir, "cv_results.csv"), index=False
        )
        bar.update(1)

        bar.set_postfix_str("predicting")
        y_val_pred  = best_model.predict(X_val)
        y_test_pred = best_model.predict(X_test)
        bar.update(1)

        bar.set_postfix_str("computing metrics")
        val_metrics   = regression_metrics(y_val,  y_val_pred)
        test_metrics  = regression_metrics(y_test, y_test_pred)
        class_metrics = per_class_metrics(y_test, y_test_pred, y_class_test)

        bar.set_postfix(
            MAE=f"{test_metrics['MAE']:.2f}",
            R2=f"{test_metrics['R2']:.3f}",
            sec=f"{elapsed:.1f}",
        )
        bar.update(1)

    # --- Persist artefacts --------------------------------------------------
    save_json(val_metrics,  os.path.join(report_dir, "val_metrics.json"))
    save_json(test_metrics, os.path.join(report_dir, "test_metrics.json"))
    class_metrics.to_csv(
        os.path.join(report_dir, "per_class_test_metrics.csv"), index=False
    )

    pd.DataFrame({
        "y_true":    y_test,
        "y_pred":    y_test_pred,
        "y_class":   y_class_test,
        "abs_error": np.abs(y_test - y_test_pred),
        "residual":  y_test - y_test_pred,
    }).to_csv(os.path.join(report_dir, "test_predictions.csv"), index=False)

    # --- Diagnostic plots ---------------------------------------------------
    title = f"{experiment_name} | {feature_space} + {model_key}"
    plot_pred_vs_true(y_test, y_test_pred, plot_dir, title)
    plot_residuals(y_test, y_test_pred, plot_dir, title)
    plot_error_by_class(y_test, y_test_pred, y_class_test, plot_dir, title)

    if model_key.startswith("mlp"):
        mlp = best_model.named_steps["regressor"]
        pd.DataFrame(mlp.training_history_).to_csv(
            os.path.join(report_dir, "mlp_history.csv"), index=False
        )
        plot_training_history(mlp.training_history_, plot_dir, title)
        try:
            mlp.save_torch_bundle(os.path.join(model_dir, "torch_bundle.pt"))
        except Exception as exc:
            log(f"Could not save torch bundle: {exc}")

    summary = {
        "experiment":       experiment_name,
        "feature_space":    feature_space,
        "n_lda_components": n_lda_components if "lda" in feature_space else None,
        "n_pca_components": n_pca_components if "pca" in feature_space else None,
        "model_key":        model_key,
        "model_label":      model_spec["label"],
        "run_key":          run_key,
        "fit_seconds":      float(elapsed),
        "best_cv_mae":      float(-search.best_score_),
        "validation_metrics": val_metrics,
        "test_metrics":       test_metrics,
    }
    save_json(summary, os.path.join(report_dir, "run_summary.json"))

    log(
        f"✓ {experiment_name} | {run_key} | "
        f"MAE={test_metrics['MAE']:.2f} | "
        f"R²={test_metrics['R2']:.3f} | "
        f"{elapsed:.1f}s"
    )

    return {
        **summary,
        "best_model":   best_model,
        "y_test_pred":  y_test_pred,
        "class_metrics": class_metrics,
        "report_dir":   report_dir,
        "plot_dir":     plot_dir,
        "model_dir":    model_dir,
    }
