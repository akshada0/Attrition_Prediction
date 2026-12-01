---
title: "Employee Attrition Prediction: Business Interpretation Report"
subtitle: "What drives attrition, who is at risk, and what to do about it"
---

# 1. Summary for decision makers

- About **17.0%** of employees left. The model separates leavers from stayers well (ROC-AUC 0.93): it catches roughly 88% of true leavers at its default setting.
- The riskiest **10% of employees (150 people)** had **66.7% attrition**, which is 3.9x the company average. The lowest-risk 70% had only 4.1%.
- Attrition is driven mainly by **low satisfaction, low engagement, poor work-life balance, heavy overtime and high absence**: factors the business can influence. Age and tenure matter little.
- **Sales** has the highest average risk and the most high-risk staff (51).
- An illustrative estimate (section 7) suggests that a targeted retention programme for the high-risk group could be worth about **10,055k** per year under stated assumptions.

# 2. What drives attrition

| Driver | Effect |
|------------------------|--------------------------------------------|
| satisfaction | x0.65 odds of leaving (protective) |
| engagement | x0.67 odds of leaving (protective) |
| monthly overtime | x1.46 odds of leaving |
| work-life balance | x0.76 odds of leaving (protective) |
| absence days | x1.26 odds of leaving |
| promotions | x0.87 odds of leaving (protective) |

(From the Logistic Regression: effect of a one standard-deviation change in the factor, other factors held constant.) Random Forest, XGBoost and the Decision Tree rank the same factors at the top.

![Figure 1: Most important factors across the four models](../outputs/figures/05_feature_importance.png)


**In plain language:** people who are less satisfied, less engaged, working long overtime or struggling with work-life balance are far more likely to leave, and these signals add up.
These are associations, not proven causes, but they point to where management attention is most likely to help.

# 3. How well can we identify at-risk employees?

Every employee was scored by a model that had never seen them (cross-validated), then grouped by score:

| Risk tier | Employees | Actual attrition | Avg risk score | Leavers | Lift vs average |
|------------|------------|----------------|----------------|----------|----------------|
| High | 150 | 66.7% | 0.86 | 100 | 3.9x |
| Medium | 300 | 37.3% | 0.72 | 112 | 2.2x |
| Low | 1050 | 4.1% | 0.19 | 43 | 0.2x |

![Figure 2: Actual attrition rises sharply with predicted risk](../outputs/figures/08_risk_deciles_dept.png)


The score ranks people well: attrition rises almost monotonically across risk deciles (under 5% in the lowest five deciles, about two thirds in the top one), so the list can be used to prioritise attention even though it cannot say who will definitely leave.

# 4. Department view

| Department | Employees | Actual attrition | Avg risk score | High-risk staff | % high risk |
|--------------------|-----------|---------------|---------------|---------------|------------|
| Sales | 298 | 24.5% | 0.47 | 51 | 17.1% |
| Customer Support | 295 | 19.7% | 0.42 | 26 | 8.8% |
| HR | 82 | 15.9% | 0.34 | 7 | 8.5% |
| Operations | 310 | 14.2% | 0.32 | 26 | 8.4% |
| Engineering | 324 | 13.3% | 0.30 | 26 | 8.0% |
| Finance | 191 | 12.6% | 0.27 | 14 | 7.3% |

Prioritise departments by both rate and size of the high-risk group. Sales stands out on both.

# 5. Who to talk to first

The ten **current** employees with the highest risk score (synthetic IDs):

| Employee | Department | Risk | Satisf. | OT hrs | WLB | Absence |
|----------|------------------|--------|--------|--------|--------|---------|
| E1565 | Sales | 0.93 | 2.300 | 60 | 1.700 | 8 |
| E2067 | Customer Support | 0.91 | 1.200 | 14 | 1.500 | 11 |
| E1408 | Sales | 0.91 | 1.600 | 50 | 1.600 | 5 |
| E2085 | Sales | 0.91 | 1.300 | 36 | 1.200 | 10 |
| E2322 | Operations | 0.89 | 2.200 | 48 | 1.700 | 9 |
| E2161 | Sales | 0.88 | 2.000 | 45 | 1.400 | 7 |
| E2340 | Engineering | 0.88 | 2.400 | 49 | 1.900 | 5 |
| E1932 | Sales | 0.88 | 2.200 | 57 | 1.300 | 8 |
| E1978 | Customer Support | 0.87 | 1.700 | 46 | 1.500 | 4 |
| E1923 | Engineering | 0.87 | 1.900 | 50 | 1.900 | 9 |

Use this list to start supportive "stay conversations", not for punitive action (see section 8).

# 6. Recommended actions

1. **Fix workload hot-spots.** Overtime and work-life balance are top drivers; review staffing and deadlines in the high-risk teams, starting with Sales.
2. **Act on satisfaction and engagement early.** Run short pulse surveys, train managers in feedback and recognition, and follow up on low scores within weeks.
3. **Stay interviews for the high-risk tier.** Have managers or HR talk to the top 10% to find the real reasons and agree one concrete change each.
4. **Watch absence as an early signal.** Rising absence days are a warning sign of disengagement or burnout; check in rather than discipline.
5. **Protect high performers.** Check how many top-rated employees appear on the high-risk list and give them career-path and recognition attention first.
6. **Re-score every quarter** and track whether the retention actions lower attrition in the targeted group compared with a comparison group.

# 7. Illustrative financial case

| Assumption or result | Value |
|---|---|
| Replacement cost per leaver (assumed) | 6 months of salary, about 402k |
| High-risk employees | 150 |
| Of whom left | 100 |
| Annual cost of this attrition | 40,221k |
| Assumed share retained by intervention (assumed) | 25% |
| **Estimated annual saving** | **10,055k** |

The replacement-cost multiple and the 25% success rate are **assumptions, not findings**; change them to match the company's own data. Amounts are in the same (thousand) units as the salary column.
Programme costs (manager time, workload changes) must be subtracted for a net figure.

# 8. Using the model responsibly

- **Decision support only.** Scores should start a conversation, never justify demotion, dismissal or reduced opportunity.
- **Fairness.** The model uses age as an input. In many places age is a protected characteristic. Its influence here is small, so test removing it (and tenure) and check scores across gender, age and other groups for bias before any real deployment.
- **Privacy and transparency.** Tell employees how data is used, restrict access to scores, and avoid sharing individual scores with line managers without guidance.
- **Monitoring.** Attrition patterns shift (market, policy, seasonality); re-validate regularly.

# 9. Limitations

The data is synthetic, the test sample is small, relationships are associations rather than causes, and the cost estimate rests on assumptions. Treat the findings as a worked method to be re-run on real company data.
