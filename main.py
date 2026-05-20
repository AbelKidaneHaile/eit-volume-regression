"""
main.py
=======
Entry point for the EIT Excitation Strategy Deep Scientific Comparison.

Run from the project root:

    python main.py

All configuration is read from ``config/``:
    settings.json    — hyperparameters, split ratios, feature-budget constants
    experiments.json — experiment definitions (set "enabled": false to skip one)
    class_volumes.json — inflation-level to volume mapping
    colors.json      — excitation and feature-space colour palettes

Outputs are written to the directory specified by ``deep_comparison_dir``
in ``config/settings.json`` (default: ``Deep_Comparison/``).
"""

import warnings
warnings.filterwarnings("ignore")

from src.config_loader import (
    DEEP_COMPARISON_DIR,
    EXPERIMENTS,
    FAIR_N_FEATURES,
    LDA_COMPONENTS_LIST,
    RANDOM_STATE,
)
from src.experiment_runner import run_deep_cross_comparison, run_single_experiment
from src.models import TORCH_AVAILABLE, XGBOOST_AVAILABLE
from src.plots import plot_final_aggregate_report
from src.utils import ensure_dir, log, seed_everything

import pandas as pd


def main() -> None:
    seed_everything(RANDOM_STATE)
    ensure_dir(DEEP_COMPARISON_DIR)

    log("\n" + "=" * 70)
    log("EIT Excitation Strategy — Deep Scientific Comparison")
    log("=" * 70)
    log("Fairness sections:")
    log("  A) Raw voltage (all features) — best achievable per excitation")
    log(f"  B) LDA-k (k={LDA_COMPONENTS_LIST}) — fair supervised separability")
    log(f"  C) PCA-{FAIR_N_FEATURES} — fair unsupervised {FAIR_N_FEATURES}-component comparison")
    log(f"  D) Random {FAIR_N_FEATURES}-channel subsets — feature-budget-controlled raw")
    log("Models: XGBoost, HistGradBoost, MLP-relu, MLP-leaky_relu")
    log(f"Output: {DEEP_COMPARISON_DIR}/")
    log("")

    if not XGBOOST_AVAILABLE:
        log("WARNING: XGBoost not available — will be skipped.")
    if not TORCH_AVAILABLE:
        log("WARNING: PyTorch not available — MLP models will be skipped.")

    enabled = [exp for exp in EXPERIMENTS if exp.get("enabled", True)]
    if not enabled:
        log("No experiments enabled in config/experiments.json. Exiting.")
        return

    all_exp_data = []
    for exp in enabled:
        try:
            comp_df, exp_data = run_single_experiment(exp)
            all_exp_data.append(exp_data)
        except FileNotFoundError as exc:
            log(f"\n  SKIP {exp['name']}: {exc}")

    if len(all_exp_data) < 2:
        log("\nNeed at least 2 experiments for cross-excitation comparison. Exiting.")
        return

    log("\n" + "=" * 70)
    log("Running cross-excitation deep comparison...")
    log("=" * 70)
    run_deep_cross_comparison(all_exp_data, DEEP_COMPARISON_DIR)
    plot_final_aggregate_report(all_exp_data, DEEP_COMPARISON_DIR)

    # Console summary
    log("\n" + "=" * 70)
    log("SUMMARY")
    log("=" * 70)
    all_dfs = [
        ed["comp_df"].assign(excitation=ed["label"])
        for ed in all_exp_data
    ]
    master = pd.concat(all_dfs)

    for fs in ["lda_2", f"pca_{FAIR_N_FEATURES}", "raw_voltage"]:
        sub = master[master["feature_space"] == fs]
        if sub.empty:
            continue
        best = (
            sub.groupby("excitation")
            .agg(best_MAE=("test_MAE", "min"), best_R2=("test_R2", "max"))
            .reset_index()
        )
        log(f"\n  Feature space: {fs}")
        log(best.to_string(index=False))

    log(f"\n  All outputs saved to: {DEEP_COMPARISON_DIR}/")
    log("  Sections:")
    log("    per_excitation/    — individual experiment results")
    log("    cross_excitation/  — fairness-controlled cross-excitation plots & tables")


if __name__ == "__main__":
    print("EIT Deep Comparison starting — main.py")
    main()
