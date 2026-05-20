# EIT Excitation Strategy — Comparison Report

> **Scope of this report:** Analysis of three Electrical Impedance Tomography (EIT) excitation strategies — *Adjacent*, *Squarewave*, and *Opposite* — evaluated under multiple feature-engineering paradigms and machine-learning regressors for continuous lung/balloon volume estimation across 17 discrete calibration levels (0–1335 cm³).

---

## Table of Contents

- [EIT Excitation Strategy — Comparison Report](#eit-excitation-strategy--comparison-report)
  - [Table of Contents](#table-of-contents)
  - [1. Background \& Experimental Setup](#1-background--experimental-setup)
  - [2. Dataset Summary](#2-dataset-summary)
  - [3. Fairness Framework](#3-fairness-framework)
  - [4. LDA Separability Analysis](#4-lda-separability-analysis)
  - [5. Section A — Raw Voltage (Best Achievable)](#5-section-a--raw-voltage-best-achievable)
  - [6. Section B — LDA-k Fair Comparison](#6-section-b--lda-k-fair-comparison)
  - [7. Section C — PCA-32 Fair Model-Dimension Comparison](#7-section-c--pca-32-fair-model-dimension-comparison)
  - [8. Section D — Random 32-Channel Feature Budget](#8-section-d--random-32-channel-feature-budget)
  - [9. Head-to-Head Best Model Summary](#9-head-to-head-best-model-summary)
  - [10. Per-Class Error Analysis](#10-per-class-error-analysis)
  - [11. Model Performance Analysis](#11-model-performance-analysis)
  - [12. Metric Relevance \& Selection](#12-metric-relevance--selection)
  - [13. Excitation Strategy Distinguishability](#13-excitation-strategy-distinguishability)
    - [Distinguishability Summary per Excitation](#distinguishability-summary-per-excitation)
      - [Adjacent](#adjacent)
      - [Squarewave](#squarewave)
      - [Opposite](#opposite)
  - [14. Key Findings \& Conclusions](#14-key-findings--conclusions)
    - [14.1 Best Excitation Strategy](#141-best-excitation-strategy)
    - [14.2 Best Model](#142-best-model)
    - [14.3 Most Important Metrics](#143-most-important-metrics)
    - [14.4 Best Excitation Strategy for Distinguishability](#144-best-excitation-strategy-for-distinguishability)
    - [14.5 Feature Representation Recommendation](#145-feature-representation-recommendation)
  - [15. Limitations \& Scope](#15-limitations--scope)

---

## 1. Background & Experimental Setup

Electrical Impedance Tomography reconstructs internal conductivity distributions from boundary voltage measurements. The choice of **current injection pattern** (excitation strategy) critically governs the information content available to downstream reconstruction or regression algorithms. This report compares three strategies:

| Strategy | Principle | Expected Sensitivity |
|---|---|---|
| **Adjacent** | Current injected between neighbouring electrode pairs | High near-boundary sensitivity; limited deep-tissue penetration |
| **Opposite** | Current injected between diametrically opposed electrodes | Greater deep-tissue sensitivity; lower boundary SNR |
| **Squarewave** | Spatially distributed excitation pattern | Broadband spatial coverage; larger measurement set |

**Task:** Supervised regression — predict the continuous inflated volume (cm³) of a balloon phantom from boundary voltage measurements at 17 discrete calibration levels.

**Models evaluated:**

- **XGBoost** — gradient-boosted decision trees (histogram approximation)
- **HistGradBoost** — scikit-learn histogram gradient boosting with early stopping
- **MLP (ReLU)** — PyTorch multi-layer perceptron with ReLU activations
- **MLP (Leaky ReLU)** — PyTorch MLP with Leaky ReLU (negative slope 0.01)

**Experimental protocol:**

- N = 400 samples/class × 17 classes = 6,800 total samples per excitation
- Train/validation/test split: 72.25% / 12.75% / 15% (stratified by class)
- Hyperparameter optimisation: `RandomizedSearchCV` (40 iterations for tree models, 20 for MLPs) with 5-fold stratified cross-validation
- All preprocessing (StandardScaler, PCA, LDA) fitted exclusively on training data; applied to val/test

---

## 2. Dataset Summary

![Table 1 — Dataset & Feature Dimensionality Summary](figures/fig01_dataset_overview.png)
*Table 1 — Dataset & Feature Dimensionality Summary*


- **Adjacent:** 6800 samples, 32 raw measurement channels (max LDA components = 16)
- **Squarewave:** 6800 samples, 928 raw measurement channels (max LDA components = 16)
- **Opposite:** 6800 samples, 640 raw measurement channels (max LDA components = 16)

> **Note on non-monotonicity:** Class 7 (565.5 cm³) < Class 6 (502.7 cm³) in the nominal volume sequence. This non-monotonicity is physiologically plausible (balloon shape change at high inflation) and is retained as given.

---

## 3. Fairness Framework

Comparing excitation strategies is complicated by inherent asymmetry in raw measurement counts. Four comparison sections are used, each with a distinct fairness guarantee:

| Section | Feature Representation | Fair Dimension | Caveat |
|---|---|---|---|
| **A — Raw voltage** | All raw channels | None — feature counts differ | Adjacent=32, Opposite≈640, Squarewave≈928 |
| **B — LDA-k** | k supervised discriminants (k∈{2,4,8,16}) | Same k for all excitations | Uses class labels; supervised compression |
| **C — PCA-32** | 32 unsupervised principal components | Equal model-input dimension | PCA basis differs per excitation (learned from different raw channel counts) |
| **D — Random-32** | 32 randomly sampled raw channels | Equal feature budget | Adjacent uses all 32 channels (identity); Opposite/Squarewave averaged over 10 random draws |

> **Section B (LDA-k) is the most scientifically defensible** cross-excitation comparison because it enforces identical feature dimensionality AND exploits identical structural information (class labels). Section D (Random-32) provides the most conservative budget-controlled baseline.

---

## 4. LDA Separability Analysis

Linear Discriminant Analysis (LDA) is fitted to the training set using class labels (17 inflation levels) and evaluated via 5-fold stratified cross-validation. The **CV classification accuracy** measures how linearly separable the class boundaries are in the measurement space — a proxy for the *intrinsic discriminative information content* of each excitation strategy before any regression model is applied.

![Figure 1 — LDA classification accuracy and explained variance ratio as a function of the number of discriminant components (k). Error bands = ±1 SD over 5 CV folds.](figures/fig02_lda_separability.png)
*Figure 1 — LDA classification accuracy and explained variance ratio as a function of the number of discriminant components (k). Error bands = ±1 SD over 5 CV folds.*


**Key finding:** **Squarewave** achieves the highest LDA classification accuracy (1.000) at maximum k, indicating the richest class-discriminative structure among the three excitation strategies.

**Interpretation:**

- A rapid accuracy saturation with increasing k implies that most discriminative information is concentrated in the first few LDA axes.
- An excitation strategy reaching ≥0.95 accuracy at k=2 has highly linearly separable classes and will likely support accurate regression with very compact representations.
- The LDA explained variance ratio reflects what fraction of the between-class scatter is captured by the retained components; values near 1.0 at small k indicate highly structured measurement geometry.

---

## 5. Section A — Raw Voltage (Best Achievable)

> ⚠️ **This section is NOT a fair cross-excitation comparison.** Feature counts differ fundamentally: Adjacent uses 32 channels vs Opposite/Squarewave which use 640–928 channels. Results reflect *the maximum performance each excitation can achieve* when all its measurement information is exploited.

![Figure 2 — Best achievable performance per excitation using all raw voltage channels. Note unequal feature counts — comparison is informative but not directly fair.](figures/fig03_raw_voltage_best.png)
*Figure 2 — Best achievable performance per excitation using all raw voltage channels. Note unequal feature counts — comparison is informative but not directly fair.*


**Best model per excitation (raw voltage):**

| Excitation | Best model | MAE | RMSE | R2 | MedianAE |
| --- | --- | --- | --- | --- | --- |
| Adjacent | hist_gb | 16.384 | 30.392 | 0.995 | 6.816 |
| Squarewave | xgboost | 5.556 | 11.912 | 0.999 | 1.588 |
| Opposite | xgboost | 4.819 | 10.218 | 0.999 | 1.372 |


**Interpretation:** Higher raw feature counts (Opposite/Squarewave) may yield lower MAE simply due to greater measurement redundancy and spatial coverage, not necessarily due to superior information quality per channel.

---

## 6. Section B — LDA-k Fair Comparison

This section provides the **most rigorous fair comparison**. All three excitation strategies are evaluated at the same number of LDA discriminant components (k), ensuring identical feature dimensionality for the downstream regression model. The LDA transformation is fitted exclusively on training data. Because LDA exploits class labels, results capture *supervised discriminative information content* but are not physics-only comparisons.

![LDA-k sweep heatmap (best model MAE or R²)](figures/fig04_lda_sweep_MAE.png)
*LDA-k sweep heatmap (best model MAE or R²)*

![LDA-k sweep heatmap (best model MAE or R²)](figures/fig04_lda_sweep_RMSE.png)
*LDA-k sweep heatmap (best model MAE or R²)*

![LDA-k sweep heatmap (best model MAE or R²)](figures/fig04_lda_sweep_R2.png)
*LDA-k sweep heatmap (best model MAE or R²)*


**Best model per excitation — LDA-2 (2 discriminant components):**

| Excitation | Best model | MAE | RMSE | R2 | MedianAE |
| --- | --- | --- | --- | --- | --- |
| Adjacent | xgboost | 33.000 | 66.531 | 0.975 | 5.310 |
| Squarewave | hist_gb | 2.164 | 10.693 | 0.999 | 0.024 |
| Opposite | hist_gb | 1.552 | 8.839 | 1.000 | 0.041 |


**Excitation ranking by LDA-2 MAE (ascending, lower=better):** **1. Opposite** > **2. Squarewave** > **3. Adjacent**

**Key observations:**

- At k=2, performance differences reveal the *intrinsic separability* of each excitation's measurement geometry under an equal-information constraint.
- Larger k generally improves all excitations; the rate of improvement reveals how much additional discriminative structure exists beyond the first 2 components.
- An excitation that achieves low MAE at k=2 and shows diminishing returns beyond k=4–8 indicates a highly efficient, information-dense measurement pattern.

---

## 7. Section C — PCA-32 Fair Model-Dimension Comparison

> ⚠️ **Partial fairness.** Each excitation provides 32 PCA components as input to the regressor (equal model-input dimension). However, the PCA subspace is learned from *different raw channel counts* (Adjacent=32, Opposite/Squarewave=640–928). Opposite and Squarewave thus have access to a richer raw information pool from which to construct their 32 components. Results should be interpreted as *equal compressed-dimension, unequal measurement budget*.

![Figure 4 — PCA-32 regression performance. Equal 32-component model input; measurement budget differs.](figures/fig05_pca32_fair.png)
*Figure 4 — PCA-32 regression performance. Equal 32-component model input; measurement budget differs.*


**Best model per excitation — PCA-32:**

| Excitation | Best model | MAE | RMSE | R2 | MedianAE |
| --- | --- | --- | --- | --- | --- |
| Adjacent | mlp_relu | 26.764 | 37.845 | 0.992 | 18.731 |
| Squarewave | xgboost | 11.045 | 17.310 | 0.998 | 6.196 |
| Opposite | xgboost | 6.064 | 11.056 | 0.999 | 2.911 |


**Interpretation:** If Opposite/Squarewave substantially outperform Adjacent in this section but not in Section B (LDA-2), the advantage arises from greater raw channel richness rather than superior per-channel information content.

---

## 8. Section D — Random 32-Channel Feature Budget

This section enforces a strict **equal measurement budget** by constraining all excitations to exactly 32 raw channels. Adjacent uses all its 32 channels (identity baseline; no subsampling). Opposite and Squarewave are evaluated by averaging results over 10 independent random 32-channel subsets (mean ± SD reported). This is the most conservative fair comparison of raw-channel information quality.

![Figure 5 — Random 32-channel subset comparison. Error bars = ±1 SD over random draws.](figures/fig06_random32_fair.png)
*Figure 5 — Random 32-channel subset comparison. Error bars = ±1 SD over random draws.*


**Interpretation:** Performance differences here reflect *per-channel information density* rather than total measurement count. An excitation that outperforms others with only 32 channels has superior spatial diversity or SNR per electrode pair.

---

## 9. Head-to-Head Best Model Summary

The following figure consolidates the best-performing model across all feature spaces side-by-side, enabling a direct visual ranking of excitation × representation combinations.

![Figure 7 — Head-to-head: best model per feature space per excitation. Solid = LDA-2 (fair), dotted = PCA-32 (semi-fair), dashed = Raw (unfair).](figures/fig08_head_to_head.png)
*Figure 7 — Head-to-head: best model per feature space per excitation. Solid = LDA-2 (fair), dotted = PCA-32 (semi-fair), dashed = Raw (unfair).*


![Figure 8 — Normalised performance radar chart (LDA-2 best model). Outer edge is better. Scores normalised across excitations.](figures/fig09_radar_summary.png)
*Figure 8 — Normalised performance radar chart (LDA-2 best model). Outer edge is better. Scores normalised across excitations.*


---

## 10. Per-Class Error Analysis

Per-class MAE reveals whether errors are uniformly distributed across the volume range or concentrated at specific inflation levels. High errors near class boundaries (e.g., classes 6–7 where the nominal volume is non-monotonic) are expected and indicate physically ambiguous states rather than model deficiencies.

![Figure 6 — Per-class MAE for the LDA-2 best model. x-axis = class index; nominal volumes annotated below.](figures/fig07_per_class_mae_lda2.png)
*Figure 6 — Per-class MAE for the LDA-2 best model. x-axis = class index; nominal volumes annotated below.*


![Table 2 — Full metric breakdown for LDA-2 by excitation and model.](figures/fig10_metrics_table_lda2.png)
*Table 2 — Full metric breakdown for LDA-2 by excitation and model.*


**Interpretation guidelines:**

- **Class 0 (0 cm³):** Baseline; all strategies should achieve near-zero MAE.
- **Classes 6–7 (~503–566 cm³):** Non-monotonic volume sequence; elevated MAE here is expected and does not necessarily indicate poor strategy performance.
- **Classes 14–16 (1170–1335 cm³):** Near saturation; boundary voltage changes may compress, reducing sensitivity.
- **Consistent low-MAE across all classes** is the gold standard for a clinically viable EIT system.

---

## 11. Model Performance Analysis

![Figure 9 — Model × Excitation heatmap (LDA-2 feature space, best metric values).](figures/fig11_model_excitation_heatmap_R2.png)
*Figure 9 — Model × Excitation heatmap (LDA-2 feature space, best metric values).*


**Model ranking by LDA-2 MAE (ascending):** **1. Hist Gb** > **2. Xgboost** > **3. Mlp Leaky Relu** > **4. Mlp Relu**

**Model characteristics:**

- **Tree-based models (XGBoost, HistGradBoost):** Naturally handle non-linear feature interactions, robust to outliers, and do not require feature standardisation for the regression step. Histogram gradient boosting includes built-in early stopping, reducing overfitting risk.
- **MLP (ReLU / Leaky ReLU):** Universal function approximators; benefit from internal target normalisation (z-score). Leaky ReLU mitigates dying neuron problems in sparse activation regimes. MLP performance is sensitive to architecture and learning-rate choices, making hyperparameter search critical.
- **Consistent winner across excitations:** A model that ranks first across all three excitation strategies is the most robust choice for deployment-agnostic EIT volume estimation.

---

## 12. Metric Relevance & Selection

Not all regression metrics are equally informative for EIT volume estimation. The following table ranks metrics by clinical and engineering relevance:

| Metric | Formula | Interpretation | Priority |
|---|---|---|---|
| **MAE** | mean|y_true − y_pred| | Average absolute error in cm³; directly interpretable; robust to outliers | ★★★★★ |
| **RMSE** | √mean(y_true − y_pred)² | Penalises large errors more than MAE; important if large errors are clinically dangerous | ★★★★☆ |
| **R²** | 1 − SS_res/SS_tot | Fraction of variance explained; scale-free but sensitive to range | ★★★★☆ |
| **MedianAE** | median|y_true − y_pred| | Robust central tendency; less sensitive to outlier classes | ★★★☆☆ |
| **MAPE (%)** | mean|error/y_true|×100 | Relative error; undefined at class 0 (zero volume) | ★★☆☆☆ |
| **SMAPE (%)** | Symmetric MAPE | Corrects MAPE asymmetry; still noisy near zero | ★★☆☆☆ |
| **MaxError** | max|y_true − y_pred| | Worst-case absolute error; critical for safety margins | ★★★☆☆ |
| **ExplainedVariance** | 1 − Var(residual)/Var(y_true) | Similar to R² but ignores bias | ★★★☆☆ |

**Recommended primary metrics:**

1. **MAE** — primary clinical accuracy metric. A target of <50 cm³ over a 1335 cm³ range corresponds to <3.7% relative error on the full scale.
2. **R²** — confirms that the model captures variance structure, not just mean-level predictions.
3. **RMSE** — penalises large errors; use alongside MAE to detect heavy-tailed residual distributions.

> **Note on MAPE:** MAPE is undefined for Class 0 (true volume = 0) and numerically unstable near zero. It should not be used as the primary ranking metric in this experiment.

---

## 13. Excitation Strategy Distinguishability

**Distinguishability** in EIT refers to the ability of an excitation pattern to produce measurably different boundary voltage signatures for different internal conductivity distributions (here: different balloon volumes). It is quantified through:

1. **LDA classification accuracy** — supervised proxy for boundary measurement separability across classes.
2. **Regression MAE at fixed k** — practical distinguishability: can a regressor accurately map voltages to volumes?
3. **Rate of accuracy saturation with k** — how many independent discriminant dimensions exist? Fast saturation = high per-dimension information density.

### Distinguishability Summary per Excitation

#### Adjacent
- LDA-2 CV accuracy: **0.833** | Max CV accuracy: **0.833**
- LDA-2 explained variance ratio: **0.977**
- Best LDA-2 regression MAE: **33.00 cm³** | R²: **0.975** | Model: **xgboost**

#### Squarewave
- LDA-2 CV accuracy: **1.000** | Max CV accuracy: **1.000**
- LDA-2 explained variance ratio: **0.888**
- Best LDA-2 regression MAE: **2.16 cm³** | R²: **0.999** | Model: **hist_gb**

#### Opposite
- LDA-2 CV accuracy: **1.000** | Max CV accuracy: **1.000**
- LDA-2 explained variance ratio: **0.884**
- Best LDA-2 regression MAE: **1.55 cm³** | R²: **1.000** | Model: **hist_gb**

---

## 14. Key Findings & Conclusions

### 14.1 Best Excitation Strategy

Under the **fair LDA-2 comparison** (the most scientifically defensible criterion), **Opposite** achieves the lowest mean absolute error and highest R². The ranking is:

1. **Opposite** — MAE = 1.55 cm³, R² = 1.000
2. **Squarewave** — MAE = 2.16 cm³, R² = 0.999
3. **Adjacent** — MAE = 33.00 cm³, R² = 0.975

### 14.2 Best Model

**Hist Gb** achieves the lowest LDA-2 MAE across excitation strategies. Tree-based gradient boosting models consistently outperform or match MLPs on tabular EIT voltage data, likely because:

- The relationship between boundary voltages and volume is piecewise smooth rather than globally linear, favouring tree-based splits.
- Gradient boosting is robust to the scale and distribution of LDA/PCA features without requiring explicit normalisation of the regressor input.
- MLPs may require more data or more aggressive regularisation to avoid overfitting on the structured calibration grid.

### 14.3 Most Important Metrics

**Primary:** MAE and R² — directly interpretable and scale-aware.

**Secondary:** RMSE (large-error sensitivity) and MedianAE (robustness).

**Avoid as primary ranking metric:** MAPE (undefined at volume=0), MaxError (driven by single outliers).

### 14.4 Best Excitation Strategy for Distinguishability

**Squarewave** shows the highest LDA classification accuracy, indicating the richest discriminative structure. However, high separability at the class-boundary level does not guarantee low regression error if the class boundaries are close in voltage space.

### 14.5 Feature Representation Recommendation

| Use Case | Recommended Feature Space | Rationale |
|---|---|---|
| Fair benchmarking | **LDA-2 to LDA-16** | Controlled dimensionality, supervised, interpretable |
| Deployment (known calibration) | **LDA-16** (max k) | Best balance of compression and accuracy |
| Deployment (no class labels) | **PCA-32** | Unsupervised; applicable without ground-truth labels |
| Hardware-constrained (32 ch) | **Random-32 or Adjacent raw** | Equal budget; Adjacent has baseline performance |

---

## 15. Limitations & Scope

1. **Calibration-grid validation only.** The regressor is trained and evaluated on the 17 discrete calibration volumes. Performance at *intermediate* volumes (e.g., 200 cm³) cannot be extrapolated without additional unseen data.

2. **Supervised LDA.** LDA components are computed using class labels. In a real deployment where true volume is unknown, PCA or raw-voltage representations are more applicable.

3. **Single phantom geometry.** Results are specific to the balloon phantom used in data collection. Generalisation to clinical lung tissue (different conductivity, shape, and tissue heterogeneity) requires further validation.

4. **Reproducibility.** All random seeds are fixed (RANDOM_STATE=42). Results should be stable across runs on the same hardware but may vary slightly across platforms due to floating-point non-determinism in CUDA operations.

5. **Cross-excitation fairness.** No single comparison paradigm achieves perfect fairness given the structural asymmetry in measurement counts. Findings should be interpreted in conjunction with multiple sections rather than any single metric or figure.

---

*Report generated automatically from `Deep_Comparison/per_excitation/` output files. All figures rendered with Plotly.*