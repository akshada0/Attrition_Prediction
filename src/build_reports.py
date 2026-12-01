"""Builds Evaluation_Report and Business_Interpretation_Report (.md + .docx) from outputs/."""
import json, subprocess
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]; OUT, REP = ROOT / "outputs", ROOT / "reports"; REP.mkdir(exist_ok=True)
R = json.load(open(OUT / "results.json"))
rd = lambda f, **k: pd.read_csv(OUT / f, **k)
base, tuned, cmp_ = rd("baseline_results.csv"), rd("tuned_results.csv"), rd("model_comparison.csv", header=[0, 1], index_col=0)
thr, imp, perm = rd("final_model_thresholds.csv", index_col=0), rd("feature_importance.csv", index_col=0), rd("permutation_importance.csv")
reg, tier, dept = rd("regression_results.csv"), rd("risk_tiers.csv"), rd("department_risk.csv")
orr, flight = rd("logreg_odds_ratios.csv"), rd("top_flight_risks.csv")
pct = lambda x: f"{x:.1%}"
IMG = lambda f, c: f"![{c}](../outputs/figures/{f})\n"
best, T = R["best_model"], R["threshold"]


def md_table(d, widths=None):
    d = d.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f": d[c] = d[c].map(lambda v: f"{v:.3f}")
    sep = "|" + "|".join("-" * (widths[i] if widths else (24 if i == 0 else 11)) for i in range(len(d.columns))) + "|"
    return "| " + " | ".join(map(str, d.columns)) + " |\n" + sep + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.values) + "\n"


bt = base[["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV ROC-AUC (mean)", "Train ROC-AUC"]]
tt = tuned[["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV ROC-AUC (mean)", "Train ROC-AUC"]]
ptab = pd.DataFrame([{"Model": k, "Best hyperparameters": ", ".join(f"{a}={b}" for a, b in v.items())} for k, v in R["params"].items()])
ft = thr.reset_index().rename(columns={"index": "Metric"})
ft.columns = ["Metric", "Threshold 0.50", f"Threshold {T:.2f} (F1-optimised)"]
imp_t = imp.head(8).reset_index().rename(columns={"index": "Feature", "Logistic Reg. |coef|": "LogReg abs coef"})
tuned_auc = tuned.set_index("Model")["ROC-AUC"]; cv_auc = tuned.set_index("Model")["CV ROC-AUC (mean)"]
top3 = cv_auc.drop('Decision Tree'); spread = top3.max() - top3.min()
bm = tuned.set_index("Model").loc[best]
nl = R["n"] * 0.2 * R["attrition_rate"]

evaluation = f"""---
title: "Employee Attrition Prediction: Evaluation Report"
subtitle: "Logistic Regression, Decision Tree, Random Forest and XGBoost"
---

# 1. Objective and data

Predict whether an employee leaves (`attrition = 1`) from {R['n']:,} HR records ({pct(R['attrition_rate'])} left). The inputs are 12 numeric attributes
(age, tenure, salary, performance, satisfaction, engagement, work-life balance, training hours, overtime, absence, promotions, years since promotion)
and department.

> **Data note:** no dataset came with the assignment, so a seeded synthetic HR dataset was generated (`src/generate_data.py`). All numbers below describe
> that data. Attrition in it was generated from a logistic-type relationship, which favours Logistic Regression; on real data the ranking of models may differ.

{IMG('01_eda.png', 'Figure 1: Attrition by department, satisfaction and overtime')}

# 2. Method

- **Split:** stratified 80/20 train/test (`random_state=42`), so both parts keep the {pct(R['attrition_rate'])} leaver share. The test set (about {int(R['n'] * 0.2)} employees, roughly {int(nl)} leavers) is used only for final scoring.
- **Preprocessing:** standardised numeric features and one-hot department inside a scikit-learn `Pipeline`, fitted on training folds only (no leakage).
- **Imbalance:** `class_weight="balanced"` (Logistic Regression, Tree, Forest) and `scale_pos_weight` (XGBoost).
- **Metrics:** Accuracy (share correct), Precision (of predicted leavers, how many truly leave), Recall (of true leavers, how many are caught), F1 (balance of the two) and ROC-AUC (ranking quality across all thresholds).
- **Improvement:** hyperparameter tuning (grid search for Logistic Regression and Decision Tree, randomised search for Random Forest and XGBoost) with stratified 5-fold cross-validation scored on ROC-AUC, then threshold tuning and feature importance.
- **Model choice rule:** the model with the highest cross-validated AUC on the training data, never the test score.

# 3. Baseline models (default settings)

{md_table(bt, [17, 13, 13, 9, 9, 10, 14, 12])}
The unconstrained Decision Tree memorises the training data (train AUC {base.set_index('Model').loc['Decision Tree', 'Train ROC-AUC']:.2f} vs test {base.set_index('Model').loc['Decision Tree', 'ROC-AUC']:.2f}), a clear case of overfitting.
Random Forest and XGBoost also reach a train AUC of about 1.0, so they too gain from regularisation.

# 4. Hyperparameter tuning and cross-validation

{md_table(ptab, [22, 60])}
Tuning mainly regularises the models: a smaller `C` for Logistic Regression and depth or leaf-size limits for the tree-based models.

# 5. Tuned model results (test set, threshold 0.50)

{md_table(tt, [17, 13, 13, 9, 9, 10, 14, 12])}
{IMG('03_baseline_vs_tuned.png', 'Figure 2: ROC-AUC before and after tuning')}
{IMG('02_roc_pr.png', 'Figure 3: ROC and precision-recall curves of the tuned models')}

**Reading the table.** Tuning lifted every model's ROC-AUC and cut the overfitting gap (the Decision Tree's test AUC rose from
{base.set_index('Model').loc['Decision Tree', 'ROC-AUC']:.2f} to {tuned_auc['Decision Tree']:.2f}). Recall is high (about 0.84 to 0.88) because the models are balanced to catch leavers, at the cost of
precision: many flagged employees do not leave. For the shallow Decision Tree, accuracy even falls versus the baseline ({base.set_index('Model').loc['Decision Tree', 'Accuracy']:.2f} to {tt.set_index('Model').loc['Decision Tree', 'Accuracy']:.2f}) while recall roughly doubles, which is the intended trade-off for a minority class.

# 6. Model selection

**{best}** was selected: highest cross-validated AUC ({cv_auc[best]:.3f}) and highest test AUC ({tuned_auc[best]:.3f}).
Two caveats matter for how much weight this ranking deserves:

1. The cross-validated AUCs of Logistic Regression, Random Forest and XGBoost differ by at most {spread:.3f} among the top three, well inside the fold-to-fold spread (about 0.02 to 0.04). They are statistically indistinguishable.
2. With only about {int(nl)} leavers in the test set, differences of 0.02 to 0.03 in any metric are within sampling noise.

A simple, interpretable model that ties the ensembles is a sensible choice for HR use, where explainability matters.

# 7. Choosing the decision threshold

The cut-off was chosen on out-of-fold training predictions (maximising F1) and applied once to the test set.

{md_table(ft, [14, 18, 30])}
{IMG('04_threshold_confusion.png', 'Figure 4: Threshold analysis and confusion matrices')}

Raising the threshold to {T:.2f} trades some recall for much higher precision (fewer false alarms). Note that the F1 curve on the training folds is fairly flat
between about 0.4 and 0.75 (left panel), so the test-set gain in F1 ({R['final_default']['F1']:.3f} to {R['final_thr']['F1']:.3f}) is partly luck of a small test set. The right threshold should be chosen by the cost of a missed leaver versus a wasted retention conversation.

# 8. Feature importance

{md_table(imp_t, [22, 14, 14, 11, 16, 8])}
{IMG('05_feature_importance.png', 'Figure 5: Top features by model')}
{IMG('06_permutation_importance.png', 'Figure 6: Permutation importance on the test set')}

All four models agree on the main drivers: **satisfaction, engagement, work-life balance and overtime**, with absenteeism next. Permutation importance on the selected model gives the same top group
(satisfaction and engagement lose the most AUC when shuffled). Demographic and tenure variables matter little.

# 9. Optional business task: regression (predict satisfaction score)

{md_table(reg, [20, 10, 10, 10, 10])}
The best model by cross-validated R² is **{R['reg_best']}**. It explains roughly {reg.set_index('Model').loc[R['reg_best'], 'Test R2']:.0%} of the variance in satisfaction on the test set, with an average error of about
{reg.set_index('Model').loc[R['reg_best'], 'Test MAE']:.2f} points on a 1-5 scale. Strongest predictors: {', '.join(list(R['reg_drivers'])[:4])}.
{IMG('07_regression.png', 'Figure 7: Satisfaction regression')}

# 10. Limitations and next steps

- Synthetic data: validate on a real HR dataset before drawing business conclusions.
- Small test set (about {int(nl)} leavers): report confidence intervals or use repeated cross-validation for the final comparison.
- The models show association, not causation; a drop in satisfaction may follow, not cause, an intention to leave.
- No time dimension: a production model should be validated on a later period than it was trained on.
- Probabilities from class-weighted models are not calibrated; calibrate (e.g. Platt scaling) before using scores as literal probabilities.

# 11. Reproducibility

`pip install -r requirements.txt`, then run `notebooks/attrition_models.ipynb` (about 1 to 2 minutes), then `python src/build_reports.py`. All randomness uses `random_state=42`.
"""
(REP / "Evaluation_Report.md").write_text(evaluation)

# ------------------------------------------------------------------ business report
hi_t = tier.set_index("risk_tier")
cb = R["cost_benefit"]
orr_i = orr.set_index("feature")
risk_up = orr[~orr.feature.str.startswith("department")].sort_values("odds_ratio_per_1SD", ascending=False)
nice = {"satisfaction_score": "satisfaction", "engagement_score": "engagement", "work_life_balance": "work-life balance", "overtime_hours_month": "monthly overtime",
        "absenteeism_days": "absence days", "monthly_salary_k": "salary", "age": "age", "tenure_years": "tenure", "promotions_last_5y": "promotions",
        "performance_rating": "performance rating", "training_hours": "training hours", "years_since_promotion": "years since promotion"}
drv = orr[~orr.feature.str.startswith("department")].assign(
    Driver=lambda d: d.feature.map(nice),
    Effect=lambda d: d.odds_ratio_per_1SD.map(lambda v: f"x{v:.2f} odds of leaving" if v > 1 else f"x{v:.2f} odds of leaving (protective)"))
drv = drv.reindex(drv.coef.abs().sort_values(ascending=False).index).head(6)[["Driver", "Effect"]]
dt = dept[["department", "employees", "actual_attrition", "avg_risk", "high_risk", "high_risk_share"]].copy()
dt["actual_attrition"], dt["high_risk_share"] = dt.actual_attrition.map(pct), dt.high_risk_share.map(pct); dt["avg_risk"] = dt.avg_risk.map(lambda v: f"{v:.2f}")
dt.columns = ["Department", "Employees", "Actual attrition", "Avg risk score", "High-risk staff", "% high risk"]
tt2 = tier.copy(); tt2["actual_attrition"] = tt2.actual_attrition.map(pct); tt2["avg_risk_score"] = tt2.avg_risk_score.map(lambda v: f"{v:.2f}")
tt2["lift_vs_average"] = tt2.lift_vs_average.map(lambda v: f"{v:.1f}x"); tt2.columns = ["Risk tier", "Employees", "Actual attrition", "Avg risk score", "Leavers", "Lift vs average"]
fl = flight.head(10)[["employee_id", "department", "risk_score", "satisfaction_score", "overtime_hours_month", "work_life_balance", "absenteeism_days"]].copy()
fl["risk_score"] = fl.risk_score.map(lambda v: f"{v:.2f}"); fl.columns = ["Employee", "Department", "Risk", "Satisf.", "OT hrs", "WLB", "Absence"]
top_dept = dept.iloc[0]

business = f"""---
title: "Employee Attrition Prediction: Business Interpretation Report"
subtitle: "What drives attrition, who is at risk, and what to do about it"
---

# 1. Summary for decision makers

- About **{pct(R['attrition_rate'])}** of employees left. The model separates leavers from stayers well (ROC-AUC {bm['ROC-AUC']:.2f}): it catches roughly {bm['Recall']:.0%} of true leavers at its default setting.
- The riskiest **10% of employees ({int(hi_t.loc['High', 'employees'])} people)** had **{pct(hi_t.loc['High', 'actual_attrition'])} attrition**, which is {hi_t.loc['High', 'lift_vs_average']:.1f}x the company average. The lowest-risk 70% had only {pct(hi_t.loc['Low', 'actual_attrition'])}.
- Attrition is driven mainly by **low satisfaction, low engagement, poor work-life balance, heavy overtime and high absence**: factors the business can influence. Age and tenure matter little.
- **{top_dept.department}** has the highest average risk and the most high-risk staff ({int(top_dept.high_risk)}).
- An illustrative estimate (section 7) suggests that a targeted retention programme for the high-risk group could be worth about **{cb['estimated_annual_saving_k']:,.0f}k** per year under stated assumptions.

# 2. What drives attrition

{md_table(drv, [24, 44])}
(From the Logistic Regression: effect of a one standard-deviation change in the factor, other factors held constant.) Random Forest, XGBoost and the Decision Tree rank the same factors at the top.

{IMG('05_feature_importance.png', 'Figure 1: Most important factors across the four models')}

**In plain language:** people who are less satisfied, less engaged, working long overtime or struggling with work-life balance are far more likely to leave, and these signals add up.
These are associations, not proven causes, but they point to where management attention is most likely to help.

# 3. How well can we identify at-risk employees?

Every employee was scored by a model that had never seen them (cross-validated), then grouped by score:

{md_table(tt2, [12, 12, 16, 16, 10, 16])}
{IMG('08_risk_deciles_dept.png', 'Figure 2: Actual attrition rises sharply with predicted risk')}

The score ranks people well: attrition rises almost monotonically across risk deciles (under 5% in the lowest five deciles, about two thirds in the top one), so the list can be used to prioritise attention even though it cannot say who will definitely leave.

# 4. Department view

{md_table(dt, [20, 11, 15, 15, 15, 12])}
Prioritise departments by both rate and size of the high-risk group. {top_dept.department} stands out on both.

# 5. Who to talk to first

The ten **current** employees with the highest risk score (synthetic IDs):

{md_table(fl, [10, 18, 8, 8, 8, 8, 9])}
Use this list to start supportive "stay conversations", not for punitive action (see section 8).

# 6. Recommended actions

1. **Fix workload hot-spots.** Overtime and work-life balance are top drivers; review staffing and deadlines in the high-risk teams, starting with {top_dept.department}.
2. **Act on satisfaction and engagement early.** Run short pulse surveys, train managers in feedback and recognition, and follow up on low scores within weeks.
3. **Stay interviews for the high-risk tier.** Have managers or HR talk to the top 10% to find the real reasons and agree one concrete change each.
4. **Watch absence as an early signal.** Rising absence days are a warning sign of disengagement or burnout; check in rather than discipline.
5. **Protect high performers.** Check how many top-rated employees appear on the high-risk list and give them career-path and recognition attention first.
6. **Re-score every quarter** and track whether the retention actions lower attrition in the targeted group compared with a comparison group.

# 7. Illustrative financial case

| Assumption or result | Value |
|---|---|
| Replacement cost per leaver (assumed) | {cb['assumed_replacement_cost_months_salary']} months of salary, about {cb['avg_replacement_cost_k']:,.0f}k |
| High-risk employees | {cb['high_tier_employees']} |
| Of whom left | {cb['high_tier_leavers']} |
| Annual cost of this attrition | {cb['annual_cost_of_high_tier_attrition_k']:,.0f}k |
| Assumed share retained by intervention (assumed) | {cb['assumed_retention_success_rate']:.0%} |
| **Estimated annual saving** | **{cb['estimated_annual_saving_k']:,.0f}k** |

The replacement-cost multiple and the 25% success rate are **assumptions, not findings**; change them to match the company's own data. Amounts are in the same (thousand) units as the salary column.
Programme costs (manager time, workload changes) must be subtracted for a net figure.

# 8. Using the model responsibly

- **Decision support only.** Scores should start a conversation, never justify demotion, dismissal or reduced opportunity.
- **Fairness.** The model uses age as an input. In many places age is a protected characteristic. Its influence here is small, so test removing it (and tenure) and check scores across gender, age and other groups for bias before any real deployment.
- **Privacy and transparency.** Tell employees how data is used, restrict access to scores, and avoid sharing individual scores with line managers without guidance.
- **Monitoring.** Attrition patterns shift (market, policy, seasonality); re-validate regularly.

# 9. Limitations

The data is synthetic, the test sample is small, relationships are associations rather than causes, and the cost estimate rests on assumptions. Treat the findings as a worked method to be re-run on real company data.
"""
(REP / "Business_Interpretation_Report.md").write_text(business)
for n in ["Evaluation_Report", "Business_Interpretation_Report"]:
    subprocess.run(["pandoc", f"{n}.md", "-o", f"{n}.docx"], cwd=REP, check=True)
print("Reports built.")
