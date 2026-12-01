"""Builds notebooks/attrition_models.ipynb (then executed with nbconvert)."""
import nbformat as nbf
from pathlib import Path
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""# Employee Attrition Prediction Models
**Goal:** predict whether an employee leaves (`attrition = 1`) and explain why.

**Contents:** 1 Data and EDA · 2 Baseline models · 3 Hyperparameter tuning + cross-validation · 4 Evaluation · 5 Threshold choice ·
6 Feature importance · 7 Regression task (satisfaction score) · 8 Business scoring

> Data note: no dataset was provided, so a seeded synthetic HR dataset (`data/employee_data.csv`) is used. Replace it with a real export of the same columns to re-run.""")

code("""
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score, cross_val_predict, RandomizedSearchCV, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve,
                             precision_recall_curve, ConfusionMatrixDisplay, mean_absolute_error, mean_squared_error, r2_score)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier, XGBRegressor
warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
SEED = 42
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
OUT, FIG = ROOT / "outputs", ROOT / "outputs" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
RES = {}
""")

md("## 1. Data and exploratory analysis")
code("""
df = pd.read_csv(ROOT / "data" / "employee_data.csv")
print("Shape:", df.shape, "| missing values:", int(df.isna().sum().sum()))
print("Attrition rate:", round(df.attrition.mean(), 3), "(class imbalance: ~1 leaver per 5 stayers)")
fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
df.groupby("department").attrition.mean().sort_values().plot.barh(ax=ax[0], title="Attrition by department")
df.groupby(pd.cut(df.satisfaction_score, [0, 2, 3, 4, 5])).attrition.mean().plot.bar(ax=ax[1], title="Attrition by satisfaction band", rot=0)
df.groupby(pd.cut(df.overtime_hours_month, [-1, 10, 20, 30, 80])).attrition.mean().plot.bar(ax=ax[2], title="Attrition by monthly overtime band", rot=0)
plt.tight_layout(); plt.savefig(FIG / "01_eda.png"); plt.show()
RES["n"], RES["attrition_rate"] = len(df), float(df.attrition.mean())
df.describe().T.round(2).head(13)
""")

md("""## 2. Train/test split and baseline models
Stratified 80/20 split (keeps the 17% leaver share in both parts). Numeric features are standardised and department is one-hot encoded inside a
`Pipeline`, so no information from the test set leaks into preprocessing. Class imbalance is handled with `class_weight="balanced"` (and `scale_pos_weight` for XGBoost).
Baselines use default settings (the Decision Tree is deliberately unconstrained to show overfitting).""")
code("""
NUM = [c for c in df.columns if c not in ("employee_id", "department", "attrition")]
CAT = ["department"]
X, y = df[NUM + CAT], df.attrition
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
spw = (ytr == 0).sum() / (ytr == 1).sum()
pre = lambda: ColumnTransformer([("num", StandardScaler(), NUM), ("cat", OneHotEncoder(drop="first"), CAT)])
def make(name):
    clf = {"Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced"),
           "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
           "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED),
           "XGBoost": XGBClassifier(eval_metric="logloss", scale_pos_weight=spw, random_state=SEED, n_jobs=1)}[name]
    return Pipeline([("pre", pre()), ("clf", clf)])
NAMES = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]

def metrics(model, Xt, yt, thr=0.5):
    p = model.predict_proba(Xt)[:, 1]; pred = (p >= thr).astype(int)
    return {"Accuracy": accuracy_score(yt, pred), "Precision": precision_score(yt, pred, zero_division=0),
            "Recall": recall_score(yt, pred), "F1": f1_score(yt, pred), "ROC-AUC": roc_auc_score(yt, p)}

base_rows = []
for n in NAMES:
    m = make(n).fit(Xtr, ytr)
    cvs = cross_val_score(make(n), Xtr, ytr, cv=cv, scoring="roc_auc")
    base_rows.append({"Model": n, **metrics(m, Xte, yte), "CV ROC-AUC (mean)": cvs.mean(), "CV ROC-AUC (std)": cvs.std(),
                      "Train ROC-AUC": roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1])})
base = pd.DataFrame(base_rows).set_index("Model").round(3)
base.to_csv(OUT / "baseline_results.csv"); base
""")

md("""## 3. Improvement: hyperparameter tuning with 5-fold cross-validation
Each model is tuned on the **training set only** with stratified 5-fold CV, optimising ROC-AUC (robust to class imbalance).
Grid search for the small spaces (Logistic Regression, Decision Tree) and randomised search for Random Forest and XGBoost.
The final model is chosen by **cross-validated** AUC, not by the test set.""")
code("""
spaces = {
 "Logistic Regression": (GridSearchCV, {"clf__C": [0.01, 0.1, 1, 10, 100]}, {}),
 "Decision Tree": (GridSearchCV, {"clf__max_depth": [3, 4, 5, 6, 8], "clf__min_samples_leaf": [5, 10, 20, 40], "clf__criterion": ["gini", "entropy"]}, {}),
 "Random Forest": (RandomizedSearchCV, {"clf__n_estimators": [200, 400], "clf__max_depth": [4, 6, 8, None], "clf__min_samples_leaf": [1, 3, 5, 10],
                                        "clf__max_features": ["sqrt", 0.5]}, {"n_iter": 12, "random_state": SEED}),
 "XGBoost": (RandomizedSearchCV, {"clf__n_estimators": [100, 200, 300], "clf__max_depth": [2, 3, 4, 5], "clf__learning_rate": [0.03, 0.05, 0.1],
                                  "clf__subsample": [0.7, 0.85, 1.0], "clf__colsample_bytree": [0.7, 1.0], "clf__min_child_weight": [1, 3, 5]}, {"n_iter": 20, "random_state": SEED}),
}
tuned, rows, params = {}, [], {}
for n in NAMES:
    S, grid, kw = spaces[n]
    s = S(make(n), grid, scoring="roc_auc", cv=cv, n_jobs=1, **kw).fit(Xtr, ytr)
    tuned[n] = s.best_estimator_; params[n] = {k.replace("clf__", ""): (v if not isinstance(v, (np.generic,)) else v.item()) for k, v in s.best_params_.items()}
    rows.append({"Model": n, **metrics(s.best_estimator_, Xte, yte), "CV ROC-AUC (mean)": s.best_score_,
                 "Train ROC-AUC": roc_auc_score(ytr, s.best_estimator_.predict_proba(Xtr)[:, 1])})
    print(f"{n}: best CV AUC {s.best_score_:.3f} | {params[n]}")
res = pd.DataFrame(rows).set_index("Model").round(3); res.to_csv(OUT / "tuned_results.csv")
best_name = res["CV ROC-AUC (mean)"].idxmax(); best = tuned[best_name]
RES["best_model"], RES["best_params"], RES["params"] = best_name, params[best_name], params
print("\\nSelected model (highest CV AUC):", best_name); res
""")

md("## 4. Evaluation: baseline vs tuned (test set)")
code("""
cmp = pd.concat({"Baseline": base[["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]], "Tuned": res[["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]]}, axis=1)
cmp.to_csv(OUT / "model_comparison.csv"); display(cmp)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for n in NAMES:
    p = tuned[n].predict_proba(Xte)[:, 1]
    f, t, _ = roc_curve(yte, p); ax[0].plot(f, t, label=f"{n} (AUC {roc_auc_score(yte, p):.3f})")
    pr, rc, _ = precision_recall_curve(yte, p); ax[1].plot(rc, pr, label=n)
ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].set(title="ROC curves (tuned models, test set)", xlabel="False positive rate", ylabel="True positive rate"); ax[0].legend(fontsize=8)
ax[1].axhline(yte.mean(), ls="--", c="k", lw=.8); ax[1].set(title="Precision-recall curves", xlabel="Recall", ylabel="Precision"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "02_roc_pr.png"); plt.show()
fig, ax = plt.subplots(figsize=(8, 3.8)); cmp.xs("ROC-AUC", axis=1, level=1).plot.bar(ax=ax, rot=0); ax.set(title="ROC-AUC: baseline vs tuned", ylim=(.5, 1)); ax.legend(["Baseline", "Tuned"])
plt.tight_layout(); plt.savefig(FIG / "03_baseline_vs_tuned.png"); plt.show()
""")

md("""## 5. Choosing the decision threshold
Attrition is the minority class, so the default 0.5 cut-off is not always best. The threshold is chosen on **out-of-fold training predictions** (maximising F1), then applied once to the untouched test set.""")
code("""
oof = cross_val_predict(best, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
ths = np.linspace(.05, .95, 91); f1s = [f1_score(ytr, oof >= t) for t in ths]
thr = float(ths[int(np.argmax(f1s))])
final_default, final_thr = metrics(best, Xte, yte, .5), metrics(best, Xte, yte, thr)
pd.DataFrame({"threshold 0.50": final_default, f"threshold {thr:.2f} (F1-optimised)": final_thr}).round(3).to_csv(OUT / "final_model_thresholds.csv")
display(pd.DataFrame({"threshold 0.50": final_default, f"threshold {thr:.2f}": final_thr}).round(3))
RES["threshold"], RES["final_default"], RES["final_thr"] = thr, final_default, final_thr
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].plot(ths, [precision_score(ytr, oof >= t, zero_division=0) for t in ths], label="Precision"); ax[0].plot(ths, [recall_score(ytr, oof >= t) for t in ths], label="Recall")
ax[0].plot(ths, f1s, label="F1"); ax[0].axvline(thr, ls="--", c="grey"); ax[0].legend(); ax[0].set(title="Threshold analysis (out-of-fold)", xlabel="Threshold")
for a, t, ttl in [(ax[1], .5, "Threshold 0.50"), (ax[2], thr, f"Threshold {thr:.2f}")]:
    ConfusionMatrixDisplay.from_predictions(yte, (best.predict_proba(Xte)[:, 1] >= t).astype(int), ax=a, colorbar=False, display_labels=["Stay", "Leave"]); a.set_title(f"{best_name}: {ttl}")
plt.tight_layout(); plt.savefig(FIG / "04_threshold_confusion.png"); plt.show()
""")

md("## 6. Feature importance")
code("""
names = [n.split("__", 1)[1] for n in best.named_steps["pre"].get_feature_names_out()]
imp = pd.DataFrame(index=names)
imp["Decision Tree"] = tuned["Decision Tree"].named_steps["clf"].feature_importances_
imp["Random Forest"] = tuned["Random Forest"].named_steps["clf"].feature_importances_
imp["XGBoost"] = tuned["XGBoost"].named_steps["clf"].feature_importances_
coef = tuned["Logistic Regression"].named_steps["clf"].coef_[0]
imp["Logistic Reg. |coef|"] = np.abs(coef) / np.abs(coef).sum()
imp["Mean"] = imp.mean(axis=1); imp = imp.sort_values("Mean", ascending=False); imp.round(3).to_csv(OUT / "feature_importance.csv")
top = imp.head(10)[::-1].drop(columns="Mean")
fig, ax = plt.subplots(figsize=(9, 5)); top.plot.barh(ax=ax, width=.8); ax.set(title="Top 10 features by model (normalised importance)"); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIG / "05_feature_importance.png"); plt.show()

pi = permutation_importance(best, Xte, yte, scoring="roc_auc", n_repeats=15, random_state=SEED, n_jobs=1)
perm = pd.DataFrame({"feature": X.columns, "AUC drop": pi.importances_mean, "std": pi.importances_std}).sort_values("AUC drop", ascending=False)
perm.round(4).to_csv(OUT / "permutation_importance.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 4.6)); p10 = perm.head(10)[::-1]; ax.barh(p10.feature, p10["AUC drop"], xerr=p10["std"]); ax.set(title=f"Permutation importance ({best_name}, test set)", xlabel="Drop in ROC-AUC when shuffled")
plt.tight_layout(); plt.savefig(FIG / "06_permutation_importance.png"); plt.show()

lr = pd.DataFrame({"feature": names, "coef": coef, "odds_ratio_per_1SD": np.exp(coef)}).sort_values("coef")
lr.round(3).to_csv(OUT / "logreg_odds_ratios.csv", index=False); display(lr.round(3))
""")

md("""## 7. Optional business task: regression (predict satisfaction score)
Predicts `satisfaction_score` (1-5) from the other attributes (attrition itself is excluded). Models are compared with 5-fold CV on the training set and scored on the test set.""")
code("""
RX = df[[c for c in NUM if c != "satisfaction_score"] + CAT]; ry = df.satisfaction_score
Rtr, Rte, rytr, ryte = train_test_split(RX, ry, test_size=.2, random_state=SEED)
rpre = lambda: ColumnTransformer([("num", StandardScaler(), [c for c in NUM if c != "satisfaction_score"]), ("cat", OneHotEncoder(drop="first"), CAT)])
rmods = {"Linear Regression": LinearRegression(), "Random Forest": RandomForestRegressor(300, min_samples_leaf=3, random_state=SEED),
         "XGBoost": XGBRegressor(n_estimators=300, max_depth=3, learning_rate=.05, subsample=.85, random_state=SEED, n_jobs=1)}
kf = KFold(5, shuffle=True, random_state=SEED); rrows, rfit = [], {}
for n, m in rmods.items():
    pipe = Pipeline([("pre", rpre()), ("reg", m)]); cvr2 = cross_val_score(pipe, Rtr, rytr, cv=kf, scoring="r2").mean()
    pipe.fit(Rtr, rytr); pr = pipe.predict(Rte); rfit[n] = pipe
    rrows.append({"Model": n, "CV R2": cvr2, "Test R2": r2_score(ryte, pr), "Test MAE": mean_absolute_error(ryte, pr), "Test RMSE": mean_squared_error(ryte, pr) ** .5})
reg = pd.DataFrame(rrows).set_index("Model").round(3); reg.to_csv(OUT / "regression_results.csv"); display(reg)
rb = reg["CV R2"].idxmax(); RES["reg_best"] = rb
pr = rfit[rb].predict(Rte)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(ryte, pr, s=8, alpha=.5); ax[0].plot([1, 5], [1, 5], "k--", lw=.8); ax[0].set(title=f"{rb}: actual vs predicted satisfaction", xlabel="Actual", ylabel="Predicted")
rp = permutation_importance(rfit[rb], Rte, ryte, scoring="r2", n_repeats=10, random_state=SEED, n_jobs=1)
rpi = pd.Series(rp.importances_mean, index=RX.columns).sort_values().tail(8); rpi.plot.barh(ax=ax[1], title="Drivers of satisfaction (permutation, R2 drop)")
plt.tight_layout(); plt.savefig(FIG / "07_regression.png"); plt.show()
RES["reg_drivers"] = rpi.sort_values(ascending=False).round(3).to_dict()
""")

md("""## 8. Business scoring
Out-of-fold probabilities (each employee is scored by a model that never saw them) give every employee an attrition risk score.
Employees are grouped into risk tiers (top 10% = High, next 20% = Medium, rest = Low) and checked against actual outcomes (lift).""")
code("""
score = cross_val_predict(best, X, y, cv=cv, method="predict_proba")[:, 1]
df["risk_score"] = score
df["risk_tier"] = pd.cut(df.risk_score.rank(pct=True), [0, .7, .9, 1.0], labels=["Low", "Medium", "High"])
tier = df.groupby("risk_tier", observed=True).agg(employees=("employee_id", "count"), actual_attrition=("attrition", "mean"), avg_risk_score=("risk_score", "mean"),
                                                 leavers=("attrition", "sum")).reindex(["High", "Medium", "Low"]).round(3)
tier["lift_vs_average"] = (tier.actual_attrition / df.attrition.mean()).round(2); tier.to_csv(OUT / "risk_tiers.csv"); display(tier)
df["decile"] = pd.qcut(df.risk_score.rank(method="first"), 10, labels=range(1, 11)).astype(int)
dec = df.groupby("decile").attrition.mean(); dec.to_csv(OUT / "decile_attrition.csv")
dept = df.groupby("department").agg(employees=("employee_id", "count"), actual_attrition=("attrition", "mean"), avg_risk=("risk_score", "mean"),
                                     high_risk=("risk_tier", lambda s: int((s == "High").sum()))).sort_values("avg_risk", ascending=False).round(3)
dept["high_risk_share"] = (dept.high_risk / dept.employees).round(3); dept.to_csv(OUT / "department_risk.csv"); display(dept)
cur = df[(df.attrition == 0)].sort_values("risk_score", ascending=False).head(25)
cols = ["employee_id", "department", "risk_score", "satisfaction_score", "overtime_hours_month", "work_life_balance", "absenteeism_days", "performance_rating", "monthly_salary_k"]
cur[cols].round(3).to_csv(OUT / "top_flight_risks.csv", index=False)
df[["employee_id", "department", "attrition", "risk_score", "risk_tier"]].round(4).to_csv(OUT / "employee_risk_scores.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].bar(dec.index, dec.values * 100, color="#d62728"); ax[0].axhline(df.attrition.mean() * 100, ls="--", c="k"); ax[0].set(title="Actual attrition by predicted-risk decile", xlabel="Risk decile (10 = highest)", ylabel="% who left")
dept.avg_risk.sort_values().plot.barh(ax=ax[1], title="Average predicted risk by department")
plt.tight_layout(); plt.savefig(FIG / "08_risk_deciles_dept.png"); plt.show()

# illustrative cost-benefit (ASSUMPTIONS - edit as needed)
REPL_MONTHS, SAVE_RATE = 6, 0.25
hi = df[df.risk_tier == "High"]; leavers = hi[hi.attrition == 1]
cost_each = REPL_MONTHS * leavers.monthly_salary_k.mean()
cb = {"assumed_replacement_cost_months_salary": REPL_MONTHS, "assumed_retention_success_rate": SAVE_RATE, "high_tier_employees": len(hi), "high_tier_leavers": int(len(leavers)),
      "avg_replacement_cost_k": float(cost_each), "annual_cost_of_high_tier_attrition_k": float(cost_each * len(leavers)), "estimated_annual_saving_k": float(cost_each * len(leavers) * SAVE_RATE)}
RES["cost_benefit"], RES["tier"] = cb, tier.reset_index().to_dict("records"); print(cb)
""")

code("""
RES["base"], RES["tuned"] = base.reset_index().to_dict("records"), res.reset_index().to_dict("records")
RES["top_features"] = imp.head(8)["Mean"].round(3).to_dict(); RES["top_perm"] = perm.head(8).set_index("feature")["AUC drop"].round(4).to_dict()
RES["reg"] = reg.reset_index().to_dict("records"); RES["dept"] = dept.reset_index().to_dict("records")
json.dump(RES, open(OUT / "results.json", "w"), indent=2, default=float); print("Saved results.json")
""")
nb["cells"] = C; nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "attrition_models.ipynb")
