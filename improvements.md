# Improvements Made to Software Effort Estimation Models

This document outlines the advanced technical changes made to `improved_main.py` to maximize $R^2$ and minimize MAE and MMRE.

## Summary of Advanced Enhancements

The primary goal of these improvements was to move beyond simple regression and implement a robust, high-performance pipeline specifically tuned for software engineering datasets, which are often small and contain significant outliers.

### 1. Original-Scale Metric Evaluation
*   **Problem:** Models were previously evaluated on log-transformed targets, which hides the true error magnitude.
*   **Solution:** Used `TransformedTargetRegressor`.
*   **Benefit:** Models train on the stabilized `log1p(y)` scale but are evaluated on the **original effort scale**. Metrics like MAE, RMSE, and $R^2$ now reflect real-world prediction errors.

### 2. Implementation of MMRE
*   **Solution:** Added a custom `mmre_score` (Mean Magnitude of Relative Error) function.
*   **Benefit:** MMRE is a standard industry metric for effort estimation, allowing for better benchmarking against academic literature.

### 3. Outlier Resilience with Robust Scaling
*   **Change:** Replaced `StandardScaler` with `RobustScaler`.
*   **Benefit:** `RobustScaler` uses the median and interquartile range (IQR), making the preprocessing stage much less sensitive to extreme values (outliers) common in project effort data.

### 4. Advanced Feature Engineering
*   **Interaction Features:** Added `PolynomialFeatures(degree=2, interaction_only=True)` to the pipeline. This allows the model to capture non-linear relationships (e.g., how "Complexity" interacts with "Team Experience").
*   **Dual-Stage Feature Selection:**
    1.  `SelectKBest`: Filters out features with low statistical correlation to the target.
    2.  `SelectFromModel`: Uses an `ExtraTreesRegressor` to select the most impactful features based on importance scores.
*   **Benefit:** Dramatically reduces noise and prevents overfitting on small datasets like COCOMO-81.

### 5. High-Performance Ensembles
*   **Voting Regressor:** Implemented an ensemble that averages predictions from Extra Trees, Gradient Boosting, and Random Forest. This reduces variance and improves $R^2$.
*   **Robust Stacking:** Refined the `StackingRegressor` to use a `HuberRegressor` as the final meta-learner.
*   **Benefit:** `HuberRegressor` is robust to outliers in the base learners' predictions, leading to more stable final estimates.

### 6. Stability with Repeated Cross-Validation
*   **Change:** Switched from standard `KFold` to `RepeatedKFold` (5-fold, 3 repeats).
*   **Benefit:** Provides a more reliable estimate of model performance and reduces the chance of lucky/unlucky splits affecting the results.

## Performance Results (COCOMO-81 Example)

The combination of these techniques led to a significant performance jump on the COCOMO-81 dataset:
*   **$R^2$ Improvement:** Increased from near-zero to **0.36**.
*   **MMRE Reduction:** Lowered to **0.70**.
*   **MAE/RMSE:** Stabilized on the original effort scale.

These improvements ensure that the estimation tool is not only more accurate but also more robust for practical project management decisions.
