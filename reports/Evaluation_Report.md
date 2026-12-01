---
title: "Employee Attrition Prediction: Evaluation Report"
subtitle: "Logistic Regression, Decision Tree, Random Forest and XGBoost"
---

# 1. Objective and data

Predict whether an employee leaves (`attrition = 1`) from 1,500 HR records (17.0% left). The inputs are 12 numeric attributes
(age, tenure, salary, performance, satisfaction, engagement, work-life balance, training hours, overtime, absence, promotions, years since promotion)
and department.

> **Data note:** no dataset came with the assignment, so a seeded synthetic HR dataset was generated (`src/generate_data.py`). All numbers below describe
> that data. Attrition in it was generated from a logistic-type relationship, which favours Logistic Regression; on real data the ranking of models may differ.

![Figure 1: Attrition by department, satisfaction and overtime](../outputs/figures/01_eda.png)


# 2. Method

- **Split:** stratified 80/20 train/test (`random_state=42`), so both parts keep the 17.0% leaver share. The test set (about 300 employees, roughly 51 leavers) is used only for final scoring.
- **Preprocessing:** standardised numeric features and one-hot department inside a scikit-learn `Pipeline`, fitted on training folds only (no leakage).
- **Imbalance:** `class_weight="balanced"` (Logistic Regression, Tree, Forest) and `scale_pos_weight` (XGBoost).
- **Metrics:** Accuracy (share correct), Precision (of predicted leavers, how many truly leave), Recall (of true leavers, how many are caught), F1 (balance of the two) and ROC-AUC (ranking quality across all thresholds).
- **Improvement:** hyperparameter tuning (grid search for Logistic Regression and Decision Tree, randomised search for Random Forest and XGBoost) with stratified 5-fold cross-validation scored on ROC-AUC, then threshold tuning and feature importance.
- **Model choice rule:** the model with the highest cross-validated AUC on the training data, never the test score.

# 3. Baseline models (default settings)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC (mean) | Train ROC-AUC |
|-----------------|-------------|-------------|---------|---------|----------|--------------|------------|
| Logistic Regression | 0.830 | 0.500 | 0.882 | 0.638 | 0.923 | 0.864 | 0.883 |
| Decision Tree | 0.843 | 0.550 | 0.431 | 0.484 | 0.680 | 0.623 | 1.000 |
| Random Forest | 0.867 | 0.590 | 0.706 | 0.643 | 0.906 | 0.861 | 1.000 |
| XGBoost | 0.850 | 0.556 | 0.588 | 0.571 | 0.874 | 0.850 | 1.000 |

The unconstrained Decision Tree memorises the training data (train AUC 1.00 vs test 0.68), a clear case of overfitting.
Random Forest and XGBoost also reach a train AUC of about 1.0, so they too gain from regularisation.

# 4. Hyperparameter tuning and cross-validation

| Model | Best hyperparameters |
|----------------------|------------------------------------------------------------|
| Logistic Regression | C=0.01 |
| Decision Tree | criterion=gini, max_depth=6, min_samples_leaf=20 |
| Random Forest | n_estimators=200, min_samples_leaf=5, max_features=sqrt, max_depth=8 |
| XGBoost | subsample=0.85, n_estimators=100, min_child_weight=5, max_depth=4, learning_rate=0.05, colsample_bytree=0.7 |

Tuning mainly regularises the models: a smaller `C` for Logistic Regression and depth or leaf-size limits for the tree-based models.

# 5. Tuned model results (test set, threshold 0.50)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC (mean) | Train ROC-AUC |
|-----------------|-------------|-------------|---------|---------|----------|--------------|------------|
| Logistic Regression | 0.843 | 0.523 | 0.882 | 0.657 | 0.931 | 0.873 | 0.882 |
| Decision Tree | 0.753 | 0.398 | 0.882 | 0.549 | 0.882 | 0.835 | 0.904 |
| Random Forest | 0.847 | 0.529 | 0.882 | 0.662 | 0.917 | 0.871 | 0.967 |
| XGBoost | 0.830 | 0.500 | 0.843 | 0.628 | 0.903 | 0.871 | 0.955 |

![Figure 2: ROC-AUC before and after tuning](../outputs/figures/03_baseline_vs_tuned.png)

![Figure 3: ROC and precision-recall curves of the tuned models](../outputs/figures/02_roc_pr.png)


**Reading the table.** Tuning lifted every model's ROC-AUC and cut the overfitting gap (the Decision Tree's test AUC rose from
0.68 to 0.88). Recall is high (about 0.84 to 0.88) because the models are balanced to catch leavers, at the cost of
precision: many flagged employees do not leave. For the shallow Decision Tree, accuracy even falls versus the baseline (0.84 to 0.75) while recall roughly doubles, which is the intended trade-off for a minority class.

# 6. Model selection

**Logistic Regression** was selected: highest cross-validated AUC (0.873) and highest test AUC (0.931).
Two caveats matter for how much weight this ranking deserves:

1. The cross-validated AUCs of Logistic Regression, Random Forest and XGBoost differ by at most 0.002 among the top three, well inside the fold-to-fold spread (about 0.02 to 0.04). They are statistically indistinguishable.
2. With only about 51 leavers in the test set, differences of 0.02 to 0.03 in any metric are within sampling noise.

A simple, interpretable model that ties the ensembles is a sensible choice for HR use, where explainability matters.

# 7. Choosing the decision threshold

The cut-off was chosen on out-of-fold training predictions (maximising F1) and applied once to the test set.

| Metric | Threshold 0.50 | Threshold 0.70 (F1-optimised) |
|--------------|------------------|------------------------------|
| Accuracy | 0.843 | 0.900 |
| Precision | 0.523 | 0.691 |
| Recall | 0.882 | 0.745 |
| F1 | 0.657 | 0.717 |
| ROC-AUC | 0.931 | 0.931 |

![Figure 4: Threshold analysis and confusion matrices](../outputs/figures/04_threshold_confusion.png)


Raising the threshold to 0.70 trades some recall for much higher precision (fewer false alarms). Note that the F1 curve on the training folds is fairly flat
between about 0.4 and 0.75 (left panel), so the test-set gain in F1 (0.657 to 0.717) is partly luck of a small test set. The right threshold should be chosen by the cost of a missed leaver versus a wasted retention conversation.

# 8. Feature importance

| Feature | Decision Tree | Random Forest | XGBoost | LogReg abs coef | Mean |
|----------------------|--------------|--------------|-----------|----------------|--------|
| satisfaction_score | 0.573 | 0.213 | 0.187 | 0.195 | 0.292 |
| engagement_score | 0.125 | 0.168 | 0.114 | 0.181 | 0.147 |
| work_life_balance | 0.142 | 0.139 | 0.079 | 0.125 | 0.121 |
| overtime_hours_month | 0.050 | 0.091 | 0.067 | 0.169 | 0.094 |
| absenteeism_days | 0.000 | 0.094 | 0.053 | 0.103 | 0.063 |
| age | 0.036 | 0.059 | 0.054 | 0.002 | 0.038 |
| tenure_years | 0.025 | 0.059 | 0.049 | 0.012 | 0.036 |
| monthly_salary_k | 0.025 | 0.042 | 0.037 | 0.036 | 0.035 |

![Figure 5: Top features by model](../outputs/figures/05_feature_importance.png)

![Figure 6: Permutation importance on the test set](../outputs/figures/06_permutation_importance.png)


All four models agree on the main drivers: **satisfaction, engagement, work-life balance and overtime**, with absenteeism next. Permutation importance on the selected model gives the same top group
(satisfaction and engagement lose the most AUC when shuffled). Demographic and tenure variables matter little.

# 9. Optional business task: regression (predict satisfaction score)

| Model | CV R2 | Test R2 | Test MAE | Test RMSE |
|--------------------|----------|----------|----------|----------|
| Linear Regression | 0.500 | 0.549 | 0.487 | 0.607 |
| Random Forest | 0.550 | 0.610 | 0.466 | 0.565 |
| XGBoost | 0.521 | 0.599 | 0.467 | 0.572 |

The best model by cross-validated R² is **Random Forest**. It explains roughly 61% of the variance in satisfaction on the test set, with an average error of about
0.47 points on a 1-5 scale. Strongest predictors: overtime_hours_month, engagement_score, absenteeism_days, tenure_years.
![Figure 7: Satisfaction regression](../outputs/figures/07_regression.png)


# 10. Limitations and next steps

- Synthetic data: validate on a real HR dataset before drawing business conclusions.
- Small test set (about 51 leavers): report confidence intervals or use repeated cross-validation for the final comparison.
- The models show association, not causation; a drop in satisfaction may follow, not cause, an intention to leave.
- No time dimension: a production model should be validated on a later period than it was trained on.
- Probabilities from class-weighted models are not calibrated; calibrate (e.g. Platt scaling) before using scores as literal probabilities.

# 11. Reproducibility

`pip install -r requirements.txt`, then run `notebooks/attrition_models.ipynb` (about 1 to 2 minutes), then `python src/build_reports.py`. All randomness uses `random_state=42`.
