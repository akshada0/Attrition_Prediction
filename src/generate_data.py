"""Generate a synthetic HR dataset (1,500 employees) with realistic structure.

Replace data/employee_data.csv with a real HR export (e.g. the IBM HR Analytics
dataset) with the same column names to re-run the whole pipeline on real data.
"""
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
N = 1500
DEPTS = ["Sales", "Engineering", "HR", "Finance", "Operations", "Customer Support"]

# (share, age, tenure, salary, perf, sat, eng, train, overtime, absent, promos, wlb, dept probs)
SEGMENTS = {
    "rising":   (0.22, 29, 3.0, 70, 4.3, 4.0, 4.1, 40, 15, 3, 1.0, 3.6, [.15, .40, .05, .10, .15, .15]),
    "burnout":  (0.15, 36, 6.0, 85, 4.2, 2.3, 2.6, 28, 45, 6, 0.5, 2.0, [.30, .25, .03, .10, .20, .12]),
    "veteran":  (0.25, 48, 14., 90, 3.4, 3.8, 3.5, 18, 8, 4, 2.0, 4.0, [.10, .15, .10, .25, .30, .10]),
    "disengaged": (0.15, 34, 4.0, 45, 2.3, 2.3, 2.0, 10, 12, 10, 0.1, 2.8, [.25, .05, .05, .05, .20, .40]),
    "newjoin":  (0.23, 25, 0.8, 40, 3.2, 3.5, 3.4, 30, 10, 3, 0.0, 3.5, [.20, .20, .08, .07, .15, .30]),
}

rows = []
for name, (share, age, ten, sal, perf, sat, eng, train, ot, ab, pr, wlb, dp) in SEGMENTS.items():
    n = int(round(N * share))
    d = pd.DataFrame({
        "age": rng.normal(age, 4.5, n),
        "tenure_years": np.abs(rng.normal(ten, max(ten * 0.35, 0.4), n)),
        "monthly_salary_k": rng.normal(sal, sal * 0.15, n),
        "performance_rating": rng.normal(perf, 0.45, n),
        "satisfaction_score": rng.normal(sat, 0.55, n),
        "engagement_score": rng.normal(eng, 0.55, n),
        "training_hours": rng.normal(train, 8, n),
        "overtime_hours_month": rng.normal(ot, 6, n),
        "absenteeism_days": rng.normal(ab, 1.8, n),
        "promotions_last_5y": rng.poisson(pr, n),
        "work_life_balance": rng.normal(wlb, 0.6, n),
        "department": rng.choice(DEPTS, n, p=dp),
        "_true_segment": name,
    })
    rows.append(d)

df = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=1).reset_index(drop=True)
df["age"] = df["age"].clip(21, 62).round().astype(int)
df["tenure_years"] = np.minimum(df["tenure_years"], df["age"] - 20).clip(0.1, 35).round(1)
df["monthly_salary_k"] = df["monthly_salary_k"].clip(25, 150).round(1)
df["performance_rating"] = df["performance_rating"].clip(1, 5).round(1)
for c in ["satisfaction_score", "engagement_score", "work_life_balance"]:
    df[c] = df[c].clip(1, 5).round(1)
df["training_hours"] = df["training_hours"].clip(0, 80).round().astype(int)
df["overtime_hours_month"] = df["overtime_hours_month"].clip(0, 80).round().astype(int)
df["absenteeism_days"] = df["absenteeism_days"].clip(0, 25).round().astype(int)
df["years_since_promotion"] = np.where(df["promotions_last_5y"] > 0,
                                       rng.uniform(0.3, 3, len(df)), df["tenure_years"]).round(1)

# Attrition (ground truth outcome, NOT used for clustering - only to profile retention risk)
logit = (-1.7 - 0.8 * (df["satisfaction_score"] - 3) - 0.5 * (df["engagement_score"] - 3)
         + 0.035 * (df["overtime_hours_month"] - 15) - 0.4 * (df["work_life_balance"] - 3)
         + 0.08 * (df["absenteeism_days"] - 4) - 0.01 * (df["monthly_salary_k"] - 60)
         - 0.04 * df["tenure_years"])
df["attrition"] = (rng.random(len(df)) < 1 / (1 + np.exp(-logit))).astype(int)

df.insert(0, "employee_id", [f"E{1000 + i}" for i in range(len(df))])
out = Path(__file__).resolve().parents[1] / "data" / "employee_data.csv"
out.parent.mkdir(exist_ok=True)
df.drop(columns="_true_segment").to_csv(out, index=False)
print(f"Saved {len(df)} rows -> {out}; attrition rate = {df['attrition'].mean():.1%}")
