# Customer Churn Prediction & Retention Strategy

An end-to-end Data Science application that predicts telecom customer churn, explains why customers leave, segments customers by risk, estimates revenue exposure and suggests practical retention actions through an interactive Streamlit dashboard.

> **Scope note:** All figures in this README were generated from the included IBM Telco sample dataset by the scripts in this repository. Revenue-at-risk figures are model-based estimates, not recorded losses. Retention recommendations are untested hypotheses, not proven treatments.

## 1. Business problem

A telecom provider wants to answer:

1. Which customers are most likely to churn?
2. Why are customers leaving?
3. Which segments have the highest churn rate?
4. Which contracts, services and payment methods are associated with churn?
5. How much recurring revenue is at risk?
6. What actions could be tested to retain high-risk customers?

The system combines SQL analytics, a compared and tuned machine-learning model, SHAP-based explainability, configurable risk bands, a rule-based strategy engine and a six-page SaaS-style dashboard.

## 2. Features

- Cleaning pipeline with documented decisions and leakage-safe preprocessing.
- 13 reusable SQL queries (CTEs, `CASE WHEN`, `GROUP BY`, `JOIN`, subqueries, window functions) executed from Python.
- Four compared models: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting.
- 5-fold stratified cross-validation, validation-based threshold tuning and a final untouched test evaluation.
- Global permutation importance plus SHAP summary and individual customer explanations.
- Out-of-fold risk scores for every historical customer (no customer scored by a model trained on them).
- Risk segmentation, revenue exposure estimates and a prioritised retention worklist.
- Streamlit dashboard with KPI cards, interactive Plotly charts, filters, sortable tables and CSV export.

## 3. Dataset

**Source:** [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) ([direct CSV](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)).

- 7,043 customer rows, 21 columns, anonymised sample data.
- Included at `data/raw/Telco-Customer-Churn.csv` so cloud deployments work without a manual upload.
- Key attributes: customer ID, gender, senior citizen, partner, dependents, tenure, phone/internet services, security/backup/protection/support add-ons, streaming services, contract, paperless billing, payment method, monthly charges, total charges, churn label.
- See `data/raw/README.md` for download instructions.

## 4. Technology stack

| Area | Tools |
|---|---|
| Language | Python 3.12 |
| Data | Pandas, NumPy |
| Database | SQLite (`database/churn.db`), SQL queries in `sql/` |
| Visualization | Plotly |
| ML | scikit-learn (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting) |
| Explainability | SHAP, permutation importance |
| Dashboard | Streamlit 1.51 |
| Notebook | Jupyter / nbformat |
| Version control | Git / GitHub |
| Deployment | Streamlit Community Cloud |

Exact tested versions are pinned in `requirements.txt`.

## 5. Architecture

```text
customer-churn-project/
├── app.py                       # Streamlit entry point + navigation
├── config.py                    # Paths, model features, risk bands
├── requirements.txt
├── data/
│   ├── raw/                     # IBM Telco CSV + source instructions
│   └── processed/               # Cleaned, scored and test-prediction CSVs
├── notebooks/
│   ├── churn_eda_and_modeling.ipynb
│   └── create_notebook.py       # Regenerates the notebook reproducibly
├── database/
│   ├── create_database.py       # Builds SQLite tables from processed data
│   └── churn.db                 # customers + predictions tables
├── sql/analysis_queries.sql     # Named analytics queries
├── src/
│   ├── data_preprocessing.py    # Loading, cleaning, ColumnTransformer
│   ├── eda.py                   # Charts + computed interpretations
│   ├── sql_analytics.py         # SQL file parser and executor
│   ├── train_model.py           # Training, tuning, model selection
│   ├── evaluate_model.py        # Metrics, curves, threshold sweep
│   ├── error_analysis.py        # Error and calibration report
│   ├── explainability.py        # Permutation importance + SHAP
│   ├── prediction.py            # Out-of-fold scoring + new predictions
│   ├── risk_segmentation.py     # Risk band summaries
│   ├── retention_strategy.py    # Rule-based recommendation engine
│   ├── revenue_analysis.py      # Revenue exposure formulas
│   └── ui.py                    # Shared Streamlit components + caches
├── models/                      # Pipeline, metadata, metrics, importance, errors
├── pages/                       # Six dashboard pages
├── assets/styles.css            # Shared design system
├── tests/test_app_smoke.py      # Headless page tests
└── docs/screenshots/            # Placeholder + capture instructions
```

## 6. Workflow

1. Project structure and configuration.
2. Dataset acquisition and profiling.
3. Cleaning and preprocessing (`src/data_preprocessing.py`).
4. EDA with interpreted charts (`src/eda.py`, notebook).
5. SQLite load and SQL analytics (`database/`, `sql/`, `src/sql_analytics.py`).
6. Model training and comparison (`src/train_model.py`).
7. Evaluation, tuning and error analysis (`src/evaluate_model.py`, `src/error_analysis.py`).
8. Explainability (`src/explainability.py`).
9. Risk segmentation, retention engine and revenue analysis (`src/prediction.py`, `src/risk_segmentation.py`, `src/retention_strategy.py`, `src/revenue_analysis.py`).
10. Streamlit dashboard (`app.py`, `pages/`).
11. Tests, documentation and deployment preparation.

## 7. Data cleaning and preprocessing

Decisions are also written to `data/processed/cleaning_report.json`.

| Issue found | Decision and reason |
|---|---|
| `TotalCharges` stored as text with 11 blanks | Coerced to numeric. All 11 blanks had `tenure == 0` (not yet billed), so they were set to `0.0`. Any other blanks would be median-imputed inside the pipeline. |
| `Churn` stored as Yes/No | Mapped to 1/0 for modelling. |
| `SeniorCitizen` stored as 0/1 | Kept as a binary categorical feature. |
| Duplicate customer IDs / rows | Dropped (none found in this dataset). |
| Invalid target or negative amounts | Removed (none found). |
| Categorical variables | One-hot encoded with `handle_unknown='ignore'` so unseen form values do not break inference. |
| Numeric variables | Median imputed and standardised. Scaling matters for Logistic Regression; keeping one pipeline for all models keeps comparison fair. |
| Class imbalance (26.5% churn) | `class_weight='balanced'` for Logistic Regression / Decision Tree, `balanced_subsample` for Random Forest; Gradient Boosting uses ROC-AUC and an explicit tuned threshold. No synthetic resampling was used. |
| Leakage prevention | `train_test_split` is stratified 60/20/20; imputation, encoding and scaling are fitted inside 5-fold CV and on the training partition only. `customerID` is never a feature. Dashboard scores are 5-fold out-of-fold. |

`TotalCharges` is cumulative billing information available at scoring time, but it is strongly related to tenure. Interpret its importance accordingly (see Limitations).

## 8. EDA findings

Generated by `src/eda.py` from the cleaned dataset; full charts and interpretations are in the notebook.

| Finding | Value |
|---|---|
| Total customers | 7,043 |
| Churned / retained | 1,869 / 5,174 |
| Churn rate / retention rate | 26.54% / 73.46% |
| Average tenure | 32.4 months |
| Average monthly charges | $64.76 |
| Total monthly recurring revenue | $456,116.60 |
| Month-to-month churn | 42.71% (vs 2.83% for two-year contracts) |
| Electronic check churn | 45.29% (highest payment method) |
| First 6 months churn | 52.9% (highest tenure group) |
| Fiber optic churn | 41.89% |
| No tech support vs with tech support | 41.64% vs 15.17% |
| Churned vs retained average tenure | 18.0 vs 37.6 months |
| Churned vs retained average charges | $74.44 vs $61.27 |

These are descriptive associations, not causal effects.

## 9. SQL analytics

`sql/analysis_queries.sql` contains named queries executed by `src/sql_analytics.py` against `database/churn.db`:

`overview_kpis`, `churn_by_contract`, `churn_by_payment_method`, `churn_by_tenure_group`, `revenue_by_segment`, `high_charge_churners`, `short_tenure_monthly_contracts`, `segment_retention_ranking`, `payment_method_churn_ranking`, `monthly_charge_bands`, `revenue_by_risk_segment`, `top_high_risk_revenue`, `risk_contract_crosstab`.

The Executive Overview KPIs, Customer Analytics segment views and Retention Strategies segment table are driven by these queries. Queries that reference `predictions` return rows once `python -m src.prediction` and `python -m database.create_database` have been run (both are part of the standard workflow).

## 10. Model development and results

Split: 4,225 train / 1,409 validation / 1,409 test, stratified, `random_state=42`. Grid search with 5-fold stratified CV on training data, scoring = ROC-AUC.

| Model | CV ROC-AUC | Validation ROC-AUC | Val F1 | Val recall | Val precision | Val accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.8500 | 0.8385 | 0.5723 | 0.5027 | 0.6643 | 0.8006 |
| Logistic Regression | 0.8481 | 0.8369 | 0.6203 | 0.7861 | 0.5122 | 0.7445 |
| Random Forest | 0.8471 | 0.8348 | 0.6367 | 0.7567 | 0.5495 | 0.7708 |
| Decision Tree | 0.8225 | 0.8147 | 0.6143 | 0.7834 | 0.5052 | 0.7388 |

**Selected:** Gradient Boosting (`n_estimators=200`, `learning_rate=0.05`, `max_depth=2`) because it had the best validation ROC-AUC and acceptable F1/recall. Accuracy was explicitly not used for selection because of class imbalance.

**Threshold:** 0.350, chosen on validation data as the F1-maximising point subject to recall ≥ 0.60.

**Held-out test metrics** (computed once, never used for tuning):

| Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---:|---:|---:|---:|---:|---:|
| 0.7835 | 0.5732 | 0.7219 | 0.6391 | 0.8451 | 0.6654 |

Confusion matrix (rows = actual retained/churned, columns = predicted retained/churned): `[[834, 201], [104, 270]]`.

**Error analysis** (`models/error_analysis.json`): 201 false positives and 104 false negatives. 198 of the false positives were month-to-month customers, which is where offer cost matters most. Probability deciles were well calibrated (e.g. decile 9: mean predicted 0.759 vs actual 0.759).

ROC and precision-recall curves, confusion matrix, threshold trade-off and the full comparison table are on the Model Performance page and in the notebook.

## 11. Explainability

- **Global:** permutation importance on the held-out test set (drop in ROC-AUC when a feature is shuffled). Top drivers: Contract (0.056), tenure (0.054), TotalCharges (0.027), InternetService (0.009), MonthlyCharges (0.008).
- **SHAP:** TreeExplainer values on encoded features, shown as a Plotly dot plot. For individual customers, encoded contributions are aggregated back to original attributes and converted to approximate probability-point changes.
- **Plain language example:** “Predicted churn probability: 71.3% (High Risk). Factors increasing risk: tenure = 1 (+16.3 pp), Contract = Month-to-month (+10.6 pp), TotalCharges = $29.85 (+8.1 pp), TechSupport = No (+4.3 pp).” The exact values come from that customer's model attributions.
- If SHAP is unavailable, a model-agnostic perturbation fallback is used and labelled as such.

Attributions describe how the model reasons; they are not causal proof.

## 12. Risk segmentation and retention strategy

Configurable bands in `config.py`: **Low** < 0.30, **Medium** 0.30–0.59, **High** ≥ 0.60. These are starting points, not cost-calibrated cut-offs.

| Segment | Customers | Share | Avg charges | Monthly revenue |
|---|---:|---:|---:|---:|
| High Risk | 963 | 13.67% | $78.88 | $75,957.45 |
| Medium Risk | 1,625 | 23.07% | $74.16 | $120,505.55 |
| Low Risk | 4,455 | 63.25% | $58.28 | $259,653.60 |

The rule engine combines risk band with real attributes:

- High risk + month-to-month → contract upgrade trial with price lock.
- High risk + high charges (75th-percentile cutoff: ~$89.85 across scored customers, ~$92.05 within the high-risk campaign view, and a $90.00 fallback for one-off prediction) → plan and pricing review.
- High risk + no tech support (with internet) → support onboarding/trial.
- High risk + tenure ≤ 12 months → first-year engagement campaign.
- Fiber optic without security/support → proactive service-quality outreach.
- Electronic check → test an automatic-payment incentive.

Every recommendation includes the reason it fired and an explicit disclaimer that effectiveness has not been tested.

## 13. Revenue-at-risk methodology

All figures are monthly and estimated from out-of-fold probabilities:

- **High-risk exposure** = `SUM(MonthlyCharges)` where `churn_probability >= 0.60` = **$75,957.45** (16.65% of total MRR).
- **Expected exposure** = `SUM(MonthlyCharges × churn_probability)` across all customers = **$138,336.34** (30.33% of total MRR).
- Average monthly charge of high-risk customers: **$78.88**.
- Total MRR: **$456,116.60**.

These are exposure estimates for planning, not cancelled or confirmed revenue. The Model Performance page includes an explicitly labelled cost scenario; it does not claim ROI.

## 14. Installation and local run

```powershell
# From the parent folder
cd customer-churn-project

# Create the environment (Python 3.12 recommended)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Clean data (optional: processed CSV is included)
python -m src.data_preprocessing

# 2. Train, tune and save the model (~2 minutes)
python -m src.train_model

# 3. Score all customers with out-of-fold probabilities (~1 minute)
python -m src.prediction

# 4. Rebuild SQLite with predictions
python -m database.create_database

# 5. Error analysis (optional; report is included)
python -m src.error_analysis

# 6. Launch the dashboard
streamlit run app.py
```

Open the URL printed by Streamlit (usually `http://localhost:8501`).

To regenerate the notebook: `python notebooks/create_notebook.py`, then open `notebooks/churn_eda_and_modeling.ipynb` in VS Code/Jupyter and run all cells.

To run smoke tests: `python -m tests.test_app_smoke`.

## 15. Screenshots

Screenshot files are intentionally not bundled: none were captured in this environment and fabricated images would be misleading. To add your own:

1. Run `streamlit run app.py`.
2. Capture one image per page (Executive Overview, Customer Analytics, Churn Prediction, High-Risk Customers, Retention Strategies, Model Performance).
3. Save PNGs to `docs/screenshots/` and embed them below.

| Page | Screenshot |
|---|---|
| Executive Overview | _add `docs/screenshots/overview.png`_ |
| Customer Analytics | _add `docs/screenshots/analytics.png`_ |
| Churn Prediction | _add `docs/screenshots/prediction.png`_ |
| High-Risk Customers | _add `docs/screenshots/high_risk.png`_ |
| Retention Strategies | _add `docs/screenshots/retention.png`_ |
| Model Performance | _add `docs/screenshots/model.png`_ |

## 16. GitHub and Streamlit Community Cloud deployment

**GitHub**

```powershell
cd customer-churn-project
git init
git add .
git commit -m "Customer churn prediction and retention strategy"
git branch -M main
git remote add origin https://github.com/sanskritigilda/customer-churn-project.git
git push -u origin main
```

The `.gitignore` excludes `.venv`, caches and temporary files. The raw CSV, processed data, SQLite DB and trained model are intentionally committed so the deployed app runs without retraining.

**Streamlit Community Cloud**

1. Push the repository to GitHub.
2. Go to <https://share.streamlit.io> → New app.
3. Repository: `customer-churn-project`; branch `main`; main file path: `app.py`; Python version `3.12`.
4. No secrets are required. Deploy.
5. If you retrain locally, re-run `src.prediction`, `database.create_database` and commit the regenerated artifacts.

All paths are derived from `config.py` relative to the project root, so no local machine paths are needed.

## 17. Limitations

- Single historical snapshot; no time-based validation, so temporal drift is unmeasured.
- `TotalCharges` is highly collinear with tenure; its importance reflects accumulated billing, not necessarily a causal driver.
- Risk bands are not calibrated against actual offer cost or retention capacity.
- Scores for historical customers are out-of-fold but come from the same snapshot, not a future period.
- Recommendations are rule-based hypotheses with no treatment-effect evidence.
- The dataset is an IBM sample; findings may not transfer to a real operator's customer base.
- SHAP local values are approximate probability-point conversions from log-odds attributions.
- The app reads static artifacts; it is not a live data pipeline.

## 18. Future improvements

- Time-based train/validation/test splits and drift monitoring.
- Cost-sensitive threshold optimisation using real retention offer costs and capacity constraints.
- Uplift modelling / A/B tests to learn which customers can actually be retained.
- Probability calibration checks beyond decile inspection.
- Segment-specific models or hierarchical features for service bundles.
- Scheduled data refresh, model registry and CI tests for retraining.
- Add measured screenshots and a short demo video after deployment.

## 19. Author

**Sanskriti Gilda** — [GitHub: sanskritigilda](https://github.com/sanskritigilda)
