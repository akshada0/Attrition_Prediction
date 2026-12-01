# Employee Attrition Prediction Models

Predicts employee attrition with **Logistic Regression, Decision Tree, Random Forest and XGBoost**, evaluated with
Accuracy, Precision, Recall, F1 and ROC-AUC, improved with hyperparameter tuning, 5-fold cross-validation, threshold selection and
feature importance. Includes the optional regression task (predict satisfaction score) and a business interpretation.

## Deliverables
| Deliverable | File |
|---|---|
| Model Notebook | `notebooks/attrition_models.ipynb` (executed, with outputs) |
| Evaluation Report | `reports/Evaluation_Report.docx` (and `.md`) |
| Business Interpretation Report | `reports/Business_Interpretation_Report.docx` (and `.md`) |

## Headline results (test set, 300 employees)
- Selected model: Logistic Regression (highest cross-validated AUC 0.873; test AUC 0.931). Random Forest and XGBoost are statistically tied (CV AUC 0.871).
- At the F1-optimised threshold (0.70): precision 0.69, recall 0.75, F1 0.72.
- Main drivers: satisfaction, engagement, work-life balance, overtime, absence.
- Riskiest 10% of employees had 67% attrition (3.9x average).

## Structure
```
data/employee_data.csv          synthetic HR data (replace with real data, same columns)
notebooks/attrition_models.ipynb  full analysis
src/                            data generator, notebook builder, report builder
outputs/                        metric tables, risk scores, figures
reports/                        evaluation and business reports
run_all.py                      reproduces everything (needs pandoc for .docx)
```

## Run
```
pip install -r requirements.txt
python run_all.py
```

> **Data note:** no dataset came with the assignment, so a seeded synthetic dataset is used. Results describe that data and should be re-validated on real data.
