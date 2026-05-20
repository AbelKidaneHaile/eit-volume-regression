# 3-D EIT Excitation Strategy Comparison for Volume Estimation 

Comparison of three EIT excitation strategies
(**Adjacent**, **Opposite**, **Squarewave**) across four fairness-controlled
feature spaces and multiple regressor families.

---

## Project structure

```
.
├── main.py                     # Entry point — run this
├── requirements.txt
│
├── config/
│   ├── settings.json           # Global hyper-parameters & split ratios
│   ├── experiments.json        # Experiment definitions (enable/disable here)
│   ├── class_volumes.json      # Inflation-level → volume mapping (cm³)
│   └── colors.json             # Colour palettes for plots
│
├── results/
│   ├── figures
│   ├── comparison_report.md
│   └── master_comparison_all_excitations.csv 
│
└── src/
    ├── __init__.py
    ├── config_loader.py        # Loads all JSON configs, exposes typed constants
    ├── utils.py                # Seeding, filesystem helpers, JSON serialisation
    ├── data_loader.py          # CSV loading + stratified train/val/test splits
    ├── transformers.py         # LDAVolumeTransformer, RandomSubsetSelector
    ├── models.py               # TorchMLP, TorchMLPRegressor, get_model_specs()
    ├── metrics.py              # regression_metrics(), per_class_metrics()
    ├── pipeline_builder.py     # make_feature_pipeline()
    ├── separability.py         # LDA separability analysis + 2D scatter
    ├── trainer.py              # train_one_configuration() — core training loop
    ├── plots.py                # plotting functions
    └── experiment_runner.py    # run_single_experiment(), run_deep_cross_comparison()
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place your datasets under the paths in config/experiments.json
#    Default layout:
#      dataset/adjacent/Experiment_1/Class_0/channel_c.csv  ... Class_16/
#      dataset/squarewave/Experiment_6/Class_0/channel_c.csv ...
#      dataset/opposite/Experiment_1/Class_0/channel_c.csv  ...

# 3. Run
python main.py
```

Outputs land in `Deep_Comparison/` (configurable in `config/settings.json`).

---

## Configuration

### `config/settings.json`
| Key | Default | Description |
|-----|---------|-------------|
| `random_state` | 42 | Global RNG seed |
| `n_classes` | 17 | Number of inflation levels |
| `n_rows_per_class` | 400 | Max rows loaded per class |
| `test_size` | 0.15 | Fraction held out as test set |
| `val_size_from_temp` | 0.1765 | Fraction of non-test data used for validation |
| `cv_folds` | 5 | Cross-validation folds for `RandomizedSearchCV` |
| `fair_n_features` | 32 | Feature budget for sections C & D |
| `lda_components_list` | [2,4,8,16,32] | LDA k values to sweep (section B) |
| `n_random_subset_repeats` | 10 | Random seeds averaged in section D |
| `mlp_max_epochs_default` | 600 | Max training epochs for MLP |
| `mlp_early_stopping_patience_default` | 60 | Early-stopping patience |

### `config/experiments.json`
Set `"enabled": false` to skip an experiment without removing it.  
The `dataset_folder` and `output_dir` paths are relative to the project root.

### `config/class_volumes.json`
Maps integer class index → nominal volume in cm³.  
> ⚠️ Class 7 (565.5 cm³) > Class 6 (502.7 cm³): non-monotonic ordering
> is preserved as-is from the experimental calibration.

---

## Fairness sections

| Section | Description | Cross-fair? |
|---------|-------------|-------------|
| **A** Raw voltage | All available channels, best achievable per excitation | ❌ feature counts differ |
| **B** LDA-k | k discriminant components, same k for all excitations | ✅ |
| **C** PCA-32 | 32 compressed features each; equal model-input dimension | ⚠️ PCA learned from different raw-channel counts |
| **D** Random-32 | Random 32-channel draw; adjacent uses all 32 (identity) | ✅ |

---

## Models

| Key | Type | Library |
|-----|------|---------|
| `xgboost` | Gradient-boosted trees | XGBoost *(optional)* |
| `hist_gb` | Histogram gradient boosting | scikit-learn |
| `mlp_relu` | Feed-forward neural network | PyTorch *(optional)* |
| `mlp_leaky_relu` | Feed-forward neural network | PyTorch *(optional)* |

XGBoost and PyTorch are **optional** — the pipeline runs without them,
using only `hist_gb`.

---

## Outputs

```
Deep_Comparison/
├── per_excitation/
│   ├── squarewave/
│   │   ├── dataset_splits/        # Saved .npy arrays
│   │   ├── models/                # Fitted joblib pipelines & torch bundles
│   │   ├── reports/               # JSON metrics, CSV predictions, LDA separability
│   │   └── plots/                 # Diagnostic plots per run
│   └── opposite/  (same structure)
│
└── cross_excitation/
    ├── plots/                     # All cross-excitation comparison figures
    │   ├── FINAL_AGGREGATE_REPORT.png
    │   ├── lda_separability_comparison.png
    │   ├── fair_lda2d_regression_comparison.png
    │   ├── fair_pca32_regression_comparison.png
    │   ├── fair_random32_regression_comparison.png
    │   ├── lda_sweep_heatmap_*.png
    │   ├── head_to_head_best_model.png
    │   ├── per_class_mae_lda2_cross_excitation.png
    │   └── radar_summary_lda2.png
    └── reports/
        ├── master_comparison_all_excitations.csv
        ├── lda_separability_all_excitations.csv
        ├── feature_dimensionality_table.csv
        ├── head_to_head_best_model.csv
        ├── full_master_comparison.csv
        └── summary_tables.xlsx
```

---

## Scope notes

- **Regression scope**: the regressor estimates *continuous* volume, but
  validation is performed only at the 17 discrete calibration levels.
  True interpolation performance at intermediate volumes cannot be assessed
  without unseen intermediate-volume data.
- **LDA uses class labels**: sections B separability metrics are
  *supervised*. They measure separability after exploiting label information,
  not physics alone.
- **PCA fairness caveat**: section C gives equal *model input dimension*
  (32 features) but PCA for Opposite/Squarewave is learned from 640–928 raw
  channels while Adjacent PCA uses only 32. This is explicitly labelled in
  all plot titles.
