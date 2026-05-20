"""
plots.py
========
All matplotlib / seaborn plotting functions used in the EIT comparison.

Per-run diagnostics
-------------------
    plot_pred_vs_true
    plot_residuals
    plot_error_by_class
    plot_training_history
    plot_within_experiment_comparison

Cross-excitation comparison
---------------------------
    plot_fair_metric_bars
    plot_lda_sweep_heatmap
    plot_head_to_head_best_model
    plot_cross_excitation_per_class
    plot_radar_summary
    plot_final_aggregate_report
"""

import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config_loader import (
    EXCITATION_COLORS,
    FAIR_N_FEATURES,
    LDA_COMPONENTS_LIST,
    N_CLASSES,
    N_RANDOM_SUBSET_REPEATS,
    class_volumes,
)
from src.utils import ensure_dir


# ============================================================
# Per-run diagnostic plots
# ============================================================

def plot_pred_vs_true(y_true, y_pred, plot_dir: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.5, s=12, linewidths=0)
    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("True volume (cm³)")
    ax.set_ylabel("Predicted volume (cm³)")
    ax.set_title(title, fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "pred_vs_true.png"), dpi=180)
    plt.close()


def plot_residuals(y_true, y_pred, plot_dir: str, title: str) -> None:
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(y_pred, residuals, alpha=0.5, s=12, linewidths=0)
    axes[0].axhline(0, color="k", lw=1, ls="--")
    axes[0].set_xlabel("Predicted volume")
    axes[0].set_ylabel("Residual")
    axes[0].set_title("Residual vs Predicted")
    axes[0].grid(True, alpha=0.3)
    axes[1].hist(residuals, bins=25, alpha=0.8)
    axes[1].axvline(0, color="k", lw=1, ls="--")
    axes[1].set_xlabel("Residual")
    axes[1].set_title("Residual histogram")
    axes[1].grid(True, alpha=0.3)
    plt.suptitle(title, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "residuals.png"), dpi=180)
    plt.close()


def plot_error_by_class(y_true, y_pred, y_class, plot_dir: str, title: str) -> None:
    df = pd.DataFrame({"class": y_class, "abs_err": np.abs(y_true - y_pred)})
    grp = df.groupby("class")["abs_err"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.errorbar(grp["class"], grp["mean"], yerr=grp["std"], marker="o", capsize=4)
    ax.set_xlabel("Class")
    ax.set_ylabel("MAE")
    ax.set_title(title, fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "abs_error_by_class.png"), dpi=180)
    plt.close()


def plot_training_history(history: list, plot_dir: str, title: str) -> None:
    if not history:
        return
    hist = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(hist["epoch"], hist["train_loss"], label="Train")
    ax.plot(hist["epoch"], hist["val_loss"],   label="Val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("SmoothL1 loss")
    ax.set_title(title, fontsize=9)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "mlp_training_history.png"), dpi=180)
    plt.close()


def plot_within_experiment_comparison(
    comp_df: pd.DataFrame, plot_dir: str, experiment_name: str
) -> None:
    ensure_dir(plot_dir)
    df = comp_df.dropna(subset=["test_MAE"]).copy()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, metric in zip(axes, ["test_MAE", "test_RMSE", "test_R2"]):
        pivot = df.pivot_table(
            index="feature_space", columns="model_key", values=metric
        )
        pivot.plot(kind="bar", ax=ax, legend=(ax is axes[-1]))
        ax.set_title(f"{experiment_name}: {metric}")
        ax.set_xlabel("Feature space")
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(plot_dir, "within_experiment_metrics.png"), dpi=200
    )
    plt.close()


# ============================================================
# Cross-excitation comparison plots
# ============================================================

def plot_lda_separability_comparison(
    sep_all: pd.DataFrame, all_exp_data: list, cross_plots: str
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ed in all_exp_data:
        sub = (
            sep_all[sep_all["excitation"] == ed["experiment"]]
            .sort_values("n_lda_components_actual")
        )
        color = EXCITATION_COLORS.get(ed["experiment"])
        axes[0].plot(
            sub["n_lda_components_actual"],
            sub["cv_lda_classification_accuracy_mean"],
            marker="o", label=ed["label"], color=color,
        )
        axes[0].fill_between(
            sub["n_lda_components_actual"],
            sub["cv_lda_classification_accuracy_mean"] - sub["cv_lda_classification_accuracy_std"],
            sub["cv_lda_classification_accuracy_mean"] + sub["cv_lda_classification_accuracy_std"],
            alpha=0.15, color=color,
        )
        axes[1].plot(
            sub["n_lda_components_actual"],
            sub["lda_explained_variance_ratio_sum"],
            marker="s", label=ed["label"], color=color,
        )
    for ax, ylabel, title in zip(
        axes,
        ["CV classification accuracy", "Explained variance ratio (sum)"],
        [
            "LDA Classification Accuracy by Excitation\n(fair: same dimensionality)",
            "LDA Explained Variance by Excitation",
        ],
    ):
        ax.set_xlabel("N LDA components")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.suptitle(
        "LDA Separability — Cross-Excitation Comparison", fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(cross_plots, "lda_separability_comparison.png"), dpi=250
    )
    plt.close()


def plot_fair_metric_bars(
    master_df: pd.DataFrame,
    excitations: list,
    exc_labels: dict,
    feature_spaces: list,
    title: str,
    fname: str,
    note: str = "",
) -> None:
    df = master_df[master_df["feature_space"].isin(feature_spaces)].copy()
    if df.empty:
        return

    metrics   = ["test_MAE", "test_RMSE", "test_R2"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, metric in zip(axes, metrics):
        grp      = df.groupby(["excitation", "model_key"])[metric].mean().reset_index()
        n_models = grp["model_key"].nunique()
        x        = np.arange(len(excitations))
        width    = 0.8 / max(n_models, 1)
        for i, model_key in enumerate(sorted(grp["model_key"].unique())):
            vals = [
                grp[
                    (grp["excitation"] == exc) & (grp["model_key"] == model_key)
                ][metric].values
                for exc in excitations
            ]
            vals = [v[0] if len(v) > 0 else float("nan") for v in vals]
            bars = ax.bar(
                x + i * width - 0.4 + width / 2,
                vals,
                width=width * 0.9,
                label=model_key,
            )
            for bar, exc in zip(bars, excitations):
                bar.set_edgecolor(EXCITATION_COLORS.get(exc, "gray"))
                bar.set_linewidth(1.5)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [exc_labels[e] for e in excitations], rotation=15
        )
        ax.set_ylabel(metric)
        ax.set_title(metric)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    plt.suptitle(title, fontweight="bold", fontsize=11)
    if note:
        plt.figtext(0.5, -0.02, note, ha="center", fontsize=8, color="gray")
    plt.tight_layout()
    plt.savefig(fname, dpi=220, bbox_inches="tight")
    plt.close()


def plot_lda_sweep_heatmap(
    master_df: pd.DataFrame,
    excitations: list,
    exc_labels: dict,
    lda_spaces: list,
    metric: str,
    cross_plots: str,
) -> None:
    df = master_df[master_df["feature_space"].isin(lda_spaces)].copy()
    if df.empty:
        return
    df["k"] = df["feature_space"].str.replace("lda_", "", regex=False).astype(int)
    pivot    = df.groupby(["excitation", "k"])[metric].min().unstack("excitation")
    pivot    = pivot[[e for e in excitations if e in pivot.columns]]

    fig, ax = plt.subplots(figsize=(8, 5))
    cmap    = "RdYlGn" if "R2" in metric else "RdYlGn_r"
    im      = ax.imshow(pivot.values, aspect="auto", cmap=cmap)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([exc_labels[e] for e in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([str(k) for k in pivot.index])
    ax.set_ylabel("N LDA components (k)")
    ax.set_xlabel("Excitation strategy")
    plt.colorbar(im, ax=ax, label=metric)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(
                    j, i, f"{val:.1f}",
                    ha="center", va="center", fontsize=9,
                    color="white" if "R2" in metric else "black",
                )
    ax.set_title(
        f"LDA-k Sweep: {metric}\n(fair: same k across all excitations, best model)",
        fontweight="bold",
    )
    plt.tight_layout()
    safe_metric = metric.replace("/", "_")
    plt.savefig(
        os.path.join(cross_plots, f"lda_sweep_heatmap_{safe_metric}.png"), dpi=220
    )
    plt.close()


def plot_head_to_head_best_model(
    master_df: pd.DataFrame,
    excitations: list,
    exc_labels: dict,
    cross_plots: str,
) -> None:
    best_rows = []
    for exc in excitations:
        sub = master_df[master_df["excitation"] == exc]
        for fs in ["lda_2", f"pca_{FAIR_N_FEATURES}", "raw_voltage"]:
            s2 = sub[sub["feature_space"] == fs]
            if s2.empty:
                continue
            row = s2.loc[s2["test_MAE"].idxmin()].copy()
            row["fs_label"] = fs
            best_rows.append(row)
    if not best_rows:
        return

    df_best = pd.DataFrame(best_rows)
    df_best.to_csv(
        os.path.join(
            cross_plots, "..", "..", "cross_excitation",
            "reports", "head_to_head_best_model.csv",
        ),
        index=False,
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    x     = np.arange(len(excitations))
    width = 0.25
    fs_label_map = {
        "lda_2":                  "LDA-2",
        f"pca_{FAIR_N_FEATURES}": f"PCA-{FAIR_N_FEATURES}",
        "raw_voltage":            "Raw (all)",
    }
    for metric, ax in zip(["test_MAE", "test_RMSE", "test_R2"], axes):
        for i, fs in enumerate(["lda_2", f"pca_{FAIR_N_FEATURES}", "raw_voltage"]):
            vals = []
            for exc in excitations:
                row = df_best[
                    (df_best["excitation"] == exc) & (df_best["fs_label"] == fs)
                ]
                vals.append(float(row[metric].values[0]) if len(row) > 0 else float("nan"))
            ax.bar(
                x + (i - 1) * width, vals,
                width=width * 0.9, label=fs_label_map.get(fs, fs),
            )
        ax.set_xticks(x)
        ax.set_xticklabels([exc_labels[e] for e in excitations])
        ax.set_ylabel(metric)
        ax.set_title(f"Best model: {metric}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.suptitle(
        "Head-to-Head: Best Model per Feature Space per Excitation",
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(cross_plots, "head_to_head_best_model.png"), dpi=220
    )
    plt.close()


def plot_cross_excitation_per_class(
    all_exp_data: list, cross_plots: str
) -> None:
    fig, ax = plt.subplots(figsize=(13, 5))
    for ed in all_exp_data:
        color     = EXCITATION_COLORS.get(ed["experiment"])
        lda2_res  = [
            r for r in ed["results"]
            if r.get("feature_space", "").startswith("lda_2")
            and r.get("y_test_pred") is not None
        ]
        if not lda2_res:
            continue
        best_r = min(lda2_res, key=lambda r: r["test_metrics"].get("MAE", 1e9))
        cm     = best_r["class_metrics"]
        if cm.empty:
            continue
        ax.plot(cm["class"], cm["MAE"], marker="o", label=ed["label"], color=color)

    ax.set_xlabel("Class (inflation level)")
    ax.set_ylabel("MAE (cm³)")
    ax.set_title(
        "Per-Class MAE — LDA-2 Best Model (Fair Comparison)", fontweight="bold"
    )
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ticks = list(range(0, N_CLASSES, 2))
    ax2.set_xticks(ticks)
    ax2.set_xticklabels(
        [f"{class_volumes[t]:.0f}" for t in ticks], fontsize=7, rotation=30
    )
    ax2.set_xlabel("Nominal volume (cm³)")
    plt.tight_layout()
    plt.savefig(
        os.path.join(cross_plots, "per_class_mae_lda2_cross_excitation.png"),
        dpi=220,
    )
    plt.close()


def plot_radar_summary(
    master_df: pd.DataFrame,
    excitations: list,
    exc_labels: dict,
    cross_plots: str,
) -> None:
    metrics_raw  = ["test_MAE", "test_RMSE", "test_R2", "test_MedianAE"]
    radar_labels = [
        "MAE\n(lower=better)", "RMSE\n(lower=better)",
        "R²\n(higher=better)", "MedianAE\n(lower=better)",
    ]
    N = len(metrics_raw)

    exc_vals = {}
    for exc in excitations:
        sub = master_df[
            (master_df["excitation"] == exc) & (master_df["feature_space"] == "lda_2")
        ]
        if sub.empty:
            continue
        best = sub.loc[sub["test_MAE"].idxmin()]
        exc_vals[exc] = [float(best.get(m, float("nan"))) for m in metrics_raw]

    if len(exc_vals) < 2:
        return

    col_vals   = {m: [exc_vals[e][i] for e in exc_vals] for i, m in enumerate(metrics_raw)}
    normalised = {}
    for exc in exc_vals:
        normed = []
        for i, m in enumerate(metrics_raw):
            vals = col_vals[m]
            lo, hi = min(vals), max(vals)
            v = exc_vals[exc][i]
            if hi == lo:
                normed.append(0.5)
            elif "R2" in m:
                normed.append((v - lo) / (hi - lo))
            else:
                normed.append(1 - (v - lo) / (hi - lo))
        normalised[exc] = normed

    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    for exc, vals in normalised.items():
        vals_plot = vals + vals[:1]
        color     = EXCITATION_COLORS.get(exc)
        ax.plot(angles, vals_plot, "o-", lw=2, label=exc_labels[exc], color=color)
        ax.fill(angles, vals_plot, alpha=0.12, color=color)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(radar_labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title(
        "LDA-2 Best Model: Normalised Performance Summary\n(outer = better)",
        fontweight="bold", pad=20,
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout()
    plt.savefig(os.path.join(cross_plots, "radar_summary_lda2.png"), dpi=220)
    plt.close()


def plot_final_aggregate_report(
    all_exp_data: list, deep_dir: str
) -> None:
    cross_plots = ensure_dir(
        os.path.join(deep_dir, "cross_excitation", "plots")
    )
    master_df = pd.concat(
        [
            ed["comp_df"].assign(
                excitation=ed["experiment"], excitation_label=ed["label"]
            )
            for ed in all_exp_data
        ],
        ignore_index=True,
    )

    excitations = [ed["experiment"] for ed in all_exp_data]
    exc_labels  = {ed["experiment"]: ed["label"] for ed in all_exp_data}
    colors      = [EXCITATION_COLORS.get(e, "gray") for e in excitations]

    fig = plt.figure(figsize=(18, 12))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    def _bar_panel(ax, series, title, ylabel, fmt=".1f"):
        vals = [series.get(e, float("nan")) for e in excitations]
        bars = ax.bar([exc_labels[e] for e in excitations], vals, color=colors)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + (2 if ylabel != "R²" else 0.01),
                    f"{v:{fmt}}",
                    ha="center", fontsize=8,
                )

    _bar_panel(
        fig.add_subplot(gs[0, 0]),
        master_df[master_df["feature_space"] == "raw_voltage"]
            .groupby("excitation")["test_MAE"].min(),
        "Best MAE: Raw Voltage\n(different feature counts — not directly fair)",
        "MAE (cm³)",
    )
    _bar_panel(
        fig.add_subplot(gs[0, 1]),
        master_df[master_df["feature_space"] == "lda_2"]
            .groupby("excitation")["test_MAE"].min(),
        "Best MAE: LDA-2 (FAIR — 2 features each)",
        "MAE (cm³)",
    )
    _bar_panel(
        fig.add_subplot(gs[0, 2]),
        master_df[master_df["feature_space"] == f"pca_{FAIR_N_FEATURES}"]
            .groupby("excitation")["test_MAE"].min(),
        f"Best MAE: PCA-{FAIR_N_FEATURES} (FAIR — {FAIR_N_FEATURES} components each)",
        "MAE (cm³)",
    )

    # LDA separability curve
    ax4     = fig.add_subplot(gs[1, 0])
    sep_dfs = [
        ed["lda_sep_df"].assign(excitation=ed["experiment"], label=ed["label"])
        for ed in all_exp_data
    ]
    sep_all = pd.concat(sep_dfs)
    for ed in all_exp_data:
        sub   = sep_all[sep_all["excitation"] == ed["experiment"]]
        color = EXCITATION_COLORS.get(ed["experiment"])
        ax4.plot(
            sub["n_lda_components_actual"],
            sub["cv_lda_classification_accuracy_mean"],
            marker="o", label=ed["label"], color=color,
        )
    ax4.set_xlabel("N LDA components")
    ax4.set_ylabel("CV Accuracy")
    ax4.set_title("LDA Separability Accuracy\n(Fair: same k)", fontsize=9)
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)

    _bar_panel(
        fig.add_subplot(gs[1, 1]),
        master_df[master_df["feature_space"] == "lda_2"]
            .groupby("excitation")["test_R2"].max(),
        "Best R²: LDA-2 (FAIR)",
        "R²",
        fmt=".3f",
    )

    # Feature reference table
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    table_data = []
    for ed in all_exp_data:
        max_lda = min(N_CLASSES - 1, ed["n_features"])
        r32     = (
            "identity (all)"
            if ed["n_features"] <= FAIR_N_FEATURES
            else f"avg {N_RANDOM_SUBSET_REPEATS} seeds"
        )
        table_data.append([
            ed["label"], ed["n_features"], max_lda,
            min(FAIR_N_FEATURES, ed["n_features"]), r32,
        ])
    tbl = ax6.table(
        cellText=table_data,
        colLabels=[
            "Excitation", "Raw feat.", "Max LDA k",
            f"PCA-{FAIR_N_FEATURES}", "Random32 method",
        ],
        loc="center", cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1.1, 1.7)
    ax6.set_title(
        "Feature Dimensionality Reference\n"
        "PCA: fair model-dimension, NOT equal measurement budget.\n"
        "Random32: adjacent uses all its 32 channels (identity).",
        fontsize=8,
    )

    plt.suptitle(
        "EIT Excitation Strategy — Deep Scientific Comparison\n"
        "Fair: LDA-k & PCA-32 comparisons. Unfair (information): raw voltage.",
        fontweight="bold", fontsize=13,
    )
    plt.savefig(
        os.path.join(cross_plots, "FINAL_AGGREGATE_REPORT.png"),
        dpi=250, bbox_inches="tight",
    )
    plt.close()
