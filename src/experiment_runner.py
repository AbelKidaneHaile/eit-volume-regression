"""
experiment_runner.py
====================
High-level orchestration of a single EIT experiment (Sections A–D) and the
cross-excitation deep comparison.

Public API
----------
    run_single_experiment(exp)          → (comp_df, exp_data_dict)
    run_deep_cross_comparison(all_exp_data, deep_dir)
"""

import os
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from src.config_loader import (
    DEEP_COMPARISON_DIR,
    EXCITATION_COLORS,
    EXPERIMENT_BAR,
    FAIR_N_FEATURES,
    LDA_COMPONENTS_LIST,
    MODEL_BAR,
    N_CLASSES,
    N_RANDOM_SUBSET_REPEATS,
    PCA_COMPONENTS_LIST,
    RANDOM_STATE,
    SECTION_BAR,
    class_volumes,
)
from src.data_loader import load_eit_dataset, make_splits
from src.models import get_model_specs
from src.plots import (
    plot_cross_excitation_per_class,
    plot_fair_metric_bars,
    plot_final_aggregate_report,
    plot_head_to_head_best_model,
    plot_lda_separability_comparison,
    plot_lda_sweep_heatmap,
    plot_radar_summary,
    plot_within_experiment_comparison,
)
from src.separability import compute_lda_separability, plot_lda_2d_scatter
from src.trainer import train_one_configuration
from src.utils import ensure_dir, log, make_output_dirs, save_json


# ============================================================
# Single experiment
# ============================================================

def run_single_experiment(exp: Dict[str, str]) -> Tuple[pd.DataFrame, Dict]:
    """
    Run the full benchmark pipeline for one EIT excitation experiment.

    Sections executed:
        A — raw voltage (all features, best achievable, not cross-fair)
        B — LDA-k sweep (fair supervised comparison)
        C — PCA-32 (fair model-dimension, not equal measurement budget)
        D — random 32-channel subset (feature-budget-controlled)

    Parameters
    ----------
    exp : dict with keys "name", "label", "dataset_folder", "output_dir"

    Returns
    -------
    comp_df  : pd.DataFrame — per-run comparison table for this experiment
    exp_data : dict         — raw data, result objects, directories, etc.
    """
    from src.utils import seed_everything
    from src.config_loader import RANDOM_STATE
    seed_everything(RANDOM_STATE)

    experiment_name = exp["name"]
    dirs = make_output_dirs(exp["output_dir"])

    log(f"\n{'='*70}")
    log(f"EXPERIMENT: {exp['label']}  ({exp['dataset_folder']})")
    log(f"{'='*70}")

    X, y_volume, y_class = load_eit_dataset(exp["dataset_folder"])
    n_features = X.shape[1]
    log(f"Shape: {X.shape}  |  n_features: {n_features}")

    # Dataset summary
    save_json(
        {
            "experiment_name":    experiment_name,
            "label":              exp["label"],
            "dataset_folder":     exp["dataset_folder"],
            "n_samples":          int(X.shape[0]),
            "n_features":         int(n_features),
            "n_classes":          N_CLASSES,
            "class_volumes":      {str(k): v for k, v in class_volumes.items()},
            "volume_monotonicity_note": (
                "Class 7 (565.5) > Class 6 (502.7): non-monotonic ordering retained as given."
            ),
            "interpolation_scope_note": (
                "Regression estimates continuous volume, but validation is only at the "
                "available nominal calibration volumes (17 discrete levels). True "
                "interpolation performance at intermediate volumes cannot be assessed "
                "without unseen intermediate-volume data."
            ),
            "pca_fairness_note": (
                f"PCA-{FAIR_N_FEATURES} gives each excitation {FAIR_N_FEATURES} compressed "
                f"features so model input dimension is equal. However, PCA components are "
                f"learned from different numbers of raw channels (adjacent=32, "
                f"opposite/squarewave=640+). This is 'fair model-dimensional comparison', "
                f"not 'equal measurement-count comparison'."
            ),
        },
        os.path.join(dirs["reports"], "dataset_summary.json"),
    )

    # Train / val / test split
    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        yc_train, yc_val, yc_test,
    ) = make_splits(X, y_volume, y_class)

    for name, arr in [
        ("X_train", X_train), ("X_test", X_test),
        ("y_test",  y_test),  ("y_class_test", yc_test),
    ]:
        np.save(os.path.join(dirs["splits"], f"{name}.npy"), arr)

    # LDA separability analysis
    sep_dir      = ensure_dir(os.path.join(dirs["reports"], "separability"))
    sep_plot_dir = ensure_dir(os.path.join(dirs["plots"],   "separability"))
    lda_sep_df   = compute_lda_separability(
        X_train, yc_train, LDA_COMPONENTS_LIST,
        experiment_name, sep_plot_dir, sep_dir,
    )
    plot_lda_2d_scatter(X_train, yc_train, experiment_name, sep_plot_dir)

    results: list = []
    model_specs   = get_model_specs()
    max_lda_k     = min(N_CLASSES - 1, n_features)

    # ----------------------------------------------------------------
    # Section A — Raw voltage
    # ----------------------------------------------------------------
    log(f"\n  [A] Raw voltage ({n_features} features) — best achievable, NOT cross-fair")
    for spec in tqdm(
        model_specs, desc=f"{experiment_name} | raw",
        position=2, leave=False, **MODEL_BAR,
    ):
        r = train_one_configuration(
            experiment_name, "raw_voltage", spec,
            X_train, y_train, yc_train,
            X_val,   y_val,   yc_val,
            X_test,  y_test,  yc_test,
            dirs,
        )
        r["fair_section"]    = "A_raw_all"
        r["n_input_features"] = n_features
        results.append(r)

    # ----------------------------------------------------------------
    # Section B — LDA-k sweep
    # ----------------------------------------------------------------
    seen_lda_k: set[int] = set()
    for k in tqdm(
        LDA_COMPONENTS_LIST, desc=f"{experiment_name} | LDA sweep",
        position=1, leave=True, **SECTION_BAR,
    ):
        actual_k = min(k, max_lda_k)
        if actual_k in seen_lda_k:
            log(f"\n  [B] LDA{k} → capped to LDA{actual_k} (already run, skipping)")
            continue
        seen_lda_k.add(actual_k)
        log(f"\n  [B] LDA{actual_k} features (requested k={k}, capped at {max_lda_k})")
        for spec in tqdm(
            model_specs, desc=f"{experiment_name} | LDA-{actual_k}",
            position=2, leave=False, **MODEL_BAR,
        ):
            r = train_one_configuration(
                experiment_name, f"lda_{actual_k}", spec,
                X_train, y_train, yc_train,
                X_val,   y_val,   yc_val,
                X_test,  y_test,  yc_test,
                dirs, n_lda_components=actual_k,
            )
            r["fair_section"]    = f"B_lda_{actual_k}"
            r["n_input_features"] = actual_k
            results.append(r)

    # ----------------------------------------------------------------
    # Section C — PCA-32
    # ----------------------------------------------------------------
    actual_pca    = min(FAIR_N_FEATURES, n_features)
    fairness_note = (
        f"Fair model-dimension ({actual_pca} PCA components), "
        f"NOT equal measurement budget (raw channels: {n_features})"
    )
    log(f"\n  [C] PCA{actual_pca} features — {fairness_note}")
    for spec in tqdm(
        model_specs, desc=f"{experiment_name} | PCA-{actual_pca}",
        position=2, leave=False, **MODEL_BAR,
    ):
        r = train_one_configuration(
            experiment_name, f"pca_{actual_pca}", spec,
            X_train, y_train, yc_train,
            X_val,   y_val,   yc_val,
            X_test,  y_test,  yc_test,
            dirs, n_pca_components=actual_pca,
        )
        r["fair_section"]    = f"C_pca_{actual_pca}"
        r["n_input_features"] = actual_pca
        r["pca_fairness_note"] = fairness_note
        results.append(r)

    # ----------------------------------------------------------------
    # Section D — Random 32-channel subset
    # ----------------------------------------------------------------
    subset_specs   = [s for s in model_specs if s["key"] in {"hist_gb", "xgboost"}][:1]
    seed_results_d = []

    if n_features <= FAIR_N_FEATURES:
        log(
            f"\n  [D] {experiment_name} has {n_features} ≤ {FAIR_N_FEATURES} features: "
            f"using raw_voltage as random32 identity baseline"
        )
        for spec in subset_specs:
            raw_res = next(
                (r for r in results
                 if r["feature_space"] == "raw_voltage" and r["model_key"] == spec["key"]),
                None,
            )
            if raw_res is not None:
                seed_results_d.append({
                    "seed":      "identity",
                    "model_key": spec["key"],
                    "test_MAE":  raw_res["test_metrics"]["MAE"],
                    "test_RMSE": raw_res["test_metrics"]["RMSE"],
                    "test_R2":   raw_res["test_metrics"]["R2"],
                    "note":      "adjacent identity: raw_voltage == random32 budget",
                })
    else:
        log(f"\n  [D] Random {FAIR_N_FEATURES}-channel subset ({N_RANDOM_SUBSET_REPEATS} seeds)")
        for repeat_seed in tqdm(
            range(N_RANDOM_SUBSET_REPEATS),
            desc=f"{experiment_name} | random32 seeds",
            position=1, leave=True, **SECTION_BAR,
        ):
            rs = RANDOM_STATE + repeat_seed
            for spec in subset_specs:
                r = train_one_configuration(
                    experiment_name, "random_subset", spec,
                    X_train, y_train, yc_train,
                    X_val,   y_val,   yc_val,
                    X_test,  y_test,  yc_test,
                    dirs, random_subset_seed=rs,
                )
                seed_results_d.append({
                    "seed":      rs,
                    "model_key": spec["key"],
                    "test_MAE":  r["test_metrics"]["MAE"],
                    "test_RMSE": r["test_metrics"]["RMSE"],
                    "test_R2":   r["test_metrics"]["R2"],
                    "note":      f"random {FAIR_N_FEATURES}-channel subset",
                })

    seed_df = pd.DataFrame(seed_results_d)
    seed_df.to_csv(
        os.path.join(dirs["reports"], "random_subset_all_seeds.csv"), index=False
    )

    if not seed_df.empty:
        agg_rows = []
        for model_key, grp in seed_df.groupby("model_key"):
            agg_rows.append({
                "model_key":     model_key,
                "test_MAE_mean": float(grp["test_MAE"].mean()),
                "test_MAE_std":  float(grp["test_MAE"].std()) if len(grp) > 1 else 0.0,
                "test_RMSE_mean": float(grp["test_RMSE"].mean()),
                "test_RMSE_std": float(grp["test_RMSE"].std()) if len(grp) > 1 else 0.0,
                "test_R2_mean":  float(grp["test_R2"].mean()),
                "test_R2_std":   float(grp["test_R2"].std()) if len(grp) > 1 else 0.0,
                "experiment":    experiment_name,
                "n_seeds":       len(grp),
                "is_identity":   (n_features <= FAIR_N_FEATURES),
            })
        agg = pd.DataFrame(agg_rows)
        agg.to_csv(
            os.path.join(dirs["reports"], "random_subset_aggregated.csv"), index=False
        )

        for _, row in agg.iterrows():
            results.append({
                "experiment":     experiment_name,
                "feature_space":  "random32_mean",
                "n_input_features": min(FAIR_N_FEATURES, n_features),
                "model_key":      row["model_key"],
                "model_label":    (
                    f"{row['model_key']} "
                    f"(random32{'_identity' if row['is_identity'] else '_avg'})"
                ),
                "run_key":        f"random32_mean__{row['model_key']}",
                "fair_section":   "D_random32",
                "fit_seconds":    0,
                "best_cv_mae":    float("nan"),
                "validation_metrics": {},
                "test_metrics": {
                    "MAE":      float(row["test_MAE_mean"]),
                    "RMSE":     float(row["test_RMSE_mean"]),
                    "R2":       float(row["test_R2_mean"]),
                    "MAE_std":  float(row["test_MAE_std"]),
                    "RMSE_std": float(row["test_RMSE_std"]),
                    "R2_std":   float(row["test_R2_std"]),
                },
                "best_model":   None,
                "y_test_pred":  None,
                "class_metrics": pd.DataFrame(),
                "report_dir":   dirs["reports"],
                "plot_dir":     dirs["plots"],
                "model_dir":    dirs["models"],
                "random32_is_identity": bool(row["is_identity"]),
            })

    # Build comparison table
    rows = []
    for r in results:
        base = {
            "experiment":      r["experiment"],
            "feature_space":   r["feature_space"],
            "fair_section":    r.get("fair_section", ""),
            "n_input_features": r.get("n_input_features", n_features),
            "model_key":       r["model_key"],
            "run_key":         r["run_key"],
            "best_cv_mae":     r["best_cv_mae"],
            "fit_seconds":     r["fit_seconds"],
        }
        base.update({f"test_{k}": v for k, v in r["test_metrics"].items()})
        rows.append(base)

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(
        os.path.join(dirs["comparison_reports"], "all_model_comparison.csv"),
        index=False,
    )
    plot_within_experiment_comparison(
        comp_df, dirs["comparison_plots"], experiment_name
    )

    return comp_df, {
        "experiment": experiment_name,
        "label":      exp["label"],
        "n_features": n_features,
        "X_test":     X_test,
        "y_test":     y_test,
        "yc_test":    yc_test,
        "X":          X,
        "y_class":    y_class,
        "results":    results,
        "lda_sep_df": lda_sep_df,
        "comp_df":    comp_df,
        "dirs":       dirs,
    }


# ============================================================
# Cross-excitation deep comparison
# ============================================================

def run_deep_cross_comparison(all_exp_data: List[Dict], deep_dir: str) -> None:
    """
    Generate all cross-excitation comparison plots and summary tables.

    Saves everything under ``<deep_dir>/cross_excitation/``.
    """
    cross_dir     = ensure_dir(os.path.join(deep_dir, "cross_excitation"))
    cross_plots   = ensure_dir(os.path.join(cross_dir, "plots"))
    cross_reports = ensure_dir(os.path.join(cross_dir, "reports"))

    all_dfs = []
    for ed in tqdm(
        all_exp_data, desc="Cross-excitation analysis",
        position=0, leave=True, **EXPERIMENT_BAR,
    ):
        df = ed["comp_df"].copy()
        df["excitation"]       = ed["experiment"]
        df["excitation_label"] = ed["label"]
        all_dfs.append(df)
    master_df = pd.concat(all_dfs, ignore_index=True)
    master_df.to_csv(
        os.path.join(cross_reports, "master_comparison_all_excitations.csv"),
        index=False,
    )

    excitations = [ed["experiment"] for ed in all_exp_data]
    exc_labels  = {ed["experiment"]: ed["label"] for ed in all_exp_data}

    # 1. LDA separability
    sep_dfs = [
        ed["lda_sep_df"].assign(excitation=ed["experiment"], label=ed["label"])
        for ed in all_exp_data
    ]
    sep_all = pd.concat(sep_dfs, ignore_index=True)
    sep_all.to_csv(
        os.path.join(cross_reports, "lda_separability_all_excitations.csv"),
        index=False,
    )
    plot_lda_separability_comparison(sep_all, all_exp_data, cross_plots)

    # 2. Fair bar plots
    plot_fair_metric_bars(
        master_df, excitations, exc_labels,
        feature_spaces=["lda_2"],
        title="Fair Comparison: LDA-2D Regression (2 features, all excitations)",
        fname=os.path.join(cross_plots, "fair_lda2d_regression_comparison.png"),
    )
    plot_fair_metric_bars(
        master_df, excitations, exc_labels,
        feature_spaces=[f"pca_{FAIR_N_FEATURES}"],
        title=(
            f"Fair Model-Dimension Comparison: PCA-{FAIR_N_FEATURES} Regression\n"
            f"({FAIR_N_FEATURES} compressed features each; NOT equal measurement budget)"
        ),
        fname=os.path.join(cross_plots, "fair_pca32_regression_comparison.png"),
        note="PCA components learned from different raw-channel counts: "
             "adjacent=32 raw, opposite/squarewave=640-928 raw.",
    )
    plot_fair_metric_bars(
        master_df, excitations, exc_labels,
        feature_spaces=["random32_mean"],
        title=(
            f"Fair Feature-Budget Comparison: Random {FAIR_N_FEATURES}-Channel Subset\n"
            f"(adjacent = identity/all channels; "
            f"opposite/squarewave = averaged over {N_RANDOM_SUBSET_REPEATS} random subsets)"
        ),
        fname=os.path.join(cross_plots, "fair_random32_regression_comparison.png"),
        note="Error bars not shown; see random_subset_aggregated.csv for mean ± std.",
    )

    # 3. LDA-k heatmaps
    lda_spaces = [f"lda_{k}" for k in LDA_COMPONENTS_LIST]
    for metric in ["test_MAE", "test_R2", "test_RMSE"]:
        plot_lda_sweep_heatmap(
            master_df, excitations, exc_labels, lda_spaces, metric, cross_plots
        )

    # 4. Raw voltage bars
    plot_fair_metric_bars(
        master_df, excitations, exc_labels,
        feature_spaces=["raw_voltage"],
        title="Best Achievable: Raw Voltage Regression (different feature counts)",
        fname=os.path.join(cross_plots, "raw_voltage_best_achievable_comparison.png"),
        note="NB: feature counts differ — adjacent=32, opposite≈640, squarewave≈928",
    )

    # 5. Head-to-head best model
    plot_head_to_head_best_model(master_df, excitations, exc_labels, cross_plots)

    # 6. Per-class MAE cross-excitation
    plot_cross_excitation_per_class(all_exp_data, cross_plots)

    # 7. Radar chart
    plot_radar_summary(master_df, excitations, exc_labels, cross_plots)

    # 8. Summary tables
    _write_summary_table(master_df, cross_reports)

    # 9. Feature dimensionality reference
    pd.DataFrame([
        {
            "Excitation":          ed["label"],
            "Raw features":        ed["n_features"],
            "LDA max components":  min(N_CLASSES - 1, ed["n_features"]),
            f"PCA-{FAIR_N_FEATURES} features": min(FAIR_N_FEATURES, ed["n_features"]),
            "Random32 method": (
                "identity (all)"
                if ed["n_features"] <= FAIR_N_FEATURES
                else f"avg {N_RANDOM_SUBSET_REPEATS} seeds"
            ),
        }
        for ed in all_exp_data
    ]).to_csv(
        os.path.join(cross_reports, "feature_dimensionality_table.csv"), index=False
    )

    log(f"\n  Cross-excitation comparison saved to: {cross_dir}")


def _write_summary_table(master_df: pd.DataFrame, cross_reports: str) -> None:
    sections = {
        "A_raw_voltage":           master_df[master_df["feature_space"] == "raw_voltage"],
        "B_lda2":                  master_df[master_df["feature_space"] == "lda_2"],
        "B_lda16":                 master_df[master_df["feature_space"] == "lda_16"],
        f"C_pca{FAIR_N_FEATURES}": master_df[master_df["feature_space"] == f"pca_{FAIR_N_FEATURES}"],
        "D_random32":              master_df[master_df["feature_space"] == "random32_mean"],
    }
    safe_cols = [
        "excitation_label", "model_key", "test_MAE", "test_RMSE",
        "test_R2", "test_MedianAE", "n_input_features", "fair_section",
    ]
    try:
        writer = pd.ExcelWriter(
            os.path.join(cross_reports, "summary_tables.xlsx"), engine="openpyxl"
        )
        for sheet_name, df in sections.items():
            if df.empty:
                continue
            available = [c for c in safe_cols if c in df.columns]
            for opt in ["test_MAPE_percent", "test_SMAPE_percent",
                        "test_MAE_std", "test_R2_std"]:
                if opt in df.columns:
                    available.append(opt)
            sort_cols = (
                ["excitation_label", "test_MAE"]
                if "excitation_label" in available
                else ["test_MAE"]
            )
            df[available].sort_values(sort_cols).to_excel(
                writer, sheet_name=sheet_name[:31], index=False
            )
        writer.close()
    except Exception as exc:
        log(f"Could not write Excel summary: {exc}")

    master_df.sort_values(["feature_space", "excitation", "test_MAE"]).to_csv(
        os.path.join(cross_reports, "full_master_comparison.csv"), index=False
    )
