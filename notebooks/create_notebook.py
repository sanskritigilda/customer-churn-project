"""Generate the EDA + modelling notebook (run once, then open in Jupyter/VS Code).

This script keeps the notebook reproducible: if the cell layout needs to change,
edit this file and re-run `python notebooks/create_notebook.py`.
"""

from pathlib import Path
import sys

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = []

md = lambda text: cells.append(nbf.v4.new_markdown_cell(text.strip()))
code = lambda text: cells.append(nbf.v4.new_code_cell(text.strip()))

md(
    """
# Customer Churn Prediction & Retention Strategy

End-to-end analysis of the IBM Telco Customer Churn dataset. This notebook covers:
data understanding, cleaning decisions, EDA, SQL analytics, model comparison,
model evaluation, explainability, risk segmentation, retention strategy and
revenue exposure. Every number shown is calculated from the dataset at runtime.

Run cells top to bottom. Supporting code lives in `src/`, so the notebook stays
readable and the Streamlit app reuses exactly the same logic.
"""
)

code(
    """
from pathlib import Path
import sys
import json

import pandas as pd
import numpy as np
from IPython.display import display, Markdown

ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT))

from config import RAW_CSV, CLEAN_CSV, DB_PATH, CLEANING_REPORT
from src.data_preprocessing import load_raw_data, profile_data, clean_data, load_clean_data
from src.eda import all_charts, findings_summary, overview_metrics

raw = load_raw_data(RAW_CSV)
print('Raw profile:')
display(pd.Series(profile_data(raw)).drop('dtypes'))
"""
)

md(
    """
## 1. Cleaning decisions

The original `TotalCharges` column is text because 11 rows contain blanks. All 11
belong to customers with `tenure == 0` (not yet billed) and are set to 0.0.
Duplicates, invalid targets and negative amounts are removed. `customerID` is
excluded from modelling. Imputation / encoding / scaling are fitted inside
cross-validation folds to avoid leakage.
"""
)

code(
    """
clean, report = clean_data(raw)
print(json.dumps({k: v for k, v in report.items() if k != 'decisions'}, indent=2))
print('\\nDecisions:')
for item in report['decisions']:
    print('-', item)

df = load_clean_data(CLEAN_CSV)
print(f'\\nClean shape: {df.shape}')
display(df.head())
"""
)

md("## 2. Customer overview")

code(
    """
overview = overview_metrics(df)
display(pd.Series(overview).to_frame('Value'))
"""
)

md(
    """
## 3. Exploratory data analysis

Each chart below is followed by a computed business interpretation. Charts are
built by `src/eda.py` and are also reused in the Streamlit dashboard.
"""
)

code(
    """
for title, fig, insight in all_charts(df):
    display(Markdown(f'### {title}'))
    fig.show()
    display(Markdown(insight))
"""
)

code(
    """
findings = findings_summary(df)
display(Markdown(f'''
### Headline findings (computed from the cleaned dataset)
- Churn rate: **{findings['overview']['churn_rate']:.2%}**
- Highest-risk contract: **{findings['worst_contract']['value']}** ({findings['worst_contract']['rate']:.2%})
- Lowest-risk contract: **{findings['best_contract']['value']}** ({findings['best_contract']['rate']:.2%})
- Electronic check churn: **{findings['worst_payment_method']['rate']:.2%}**
- Fiber optic churn: **{findings['fiber_churn_rate']:.2%}**
- No tech support vs yes: **{findings['tech_support_no_rate']:.2%} vs {findings['tech_support_yes_rate']:.2%}**
'''))
"""
)

md(
    """
## 4. SQL analytics

The cleaned data is loaded into SQLite by `database/create_database.py`.
Queries are stored in `sql/analysis_queries.sql` and executed by
`src/sql_analytics.py`; this is the same path used by the web application.
"""
)

code(
    """
from src.sql_analytics import get_queries, run_query

queries = get_queries()
print('Available named queries:', ', '.join(sorted(queries)))
for name in ['overview_kpis', 'churn_by_contract', 'churn_by_tenure_group', 'revenue_by_segment']:
    display(Markdown(f'#### `{name}`'))
    display(run_query(name).head(10))
"""
)

md(
    """
## 5. Model development and evaluation

Four models are compared with the same train / validation / test split.
Hyperparameter search uses 5-fold stratified cross-validation on the training
partition. The decision threshold is tuned on the validation partition, and the
final, untouched test partition is used for the reported metrics.
"""
)

code(
    """
from src.train_model import run_training_pipeline
from src.evaluate_model import load_evaluation_results, comparison_table, plot_confusion_matrix, plot_roc_pr_curves

results = run_training_pipeline()
display(comparison_table(results['comparison']))
"""
)

code(
    """
evaluation = load_evaluation_results()
display(Markdown(f"**Selected model:** {evaluation['selected_model']}  "))
display(Markdown(f"**Chosen threshold:** {evaluation['threshold']:.3f}  "))
display(Markdown(f"**Selection rationale:** {evaluation['selection_rationale']}"))
plot_confusion_matrix(evaluation['confusion_matrix']).show()
for fig in plot_roc_pr_curves(evaluation):
    fig.show()
"""
)

md(
    """
## 6. Explainability

Global importance comes from permutation importance on the untouched test set.
If SHAP is installed, a SHAP summary and local attributions are also produced.
Local attributions are aggregated back to original customer attributes.
"""
)

code(
    """
from src.explainability import load_feature_importance, plot_global_importance, explain_customer

importance = load_feature_importance()
display(importance.head(15))
plot_global_importance(importance).show()

sample = df.iloc[0]
explanation = explain_customer(sample)
display(Markdown(explanation['plain_language']))
display(pd.DataFrame(explanation['drivers']).head(8))
"""
)

md(
    """
## 7. Risk segmentation, retention strategies and revenue exposure

Risk bands are configurable in `config.py`. Revenue at risk is an **estimate**:
high-risk exposure sums monthly charges of customers above the high-risk
threshold; expected exposure sums monthly charge x predicted churn probability.
"""
)

code(
    """
from src.prediction import score_all_customers
from src.revenue_analysis import revenue_summary, revenue_by_risk_segment

scored = score_all_customers()
display(scored[['customerID', 'churn_probability', 'risk_category', 'MonthlyCharges']].head())
display(pd.Series(revenue_summary(scored)).to_frame('Value'))
display(revenue_by_risk_segment(scored))
"""
)

code(
    """
from src.retention_strategy import recommend_for_customer, campaign_summary

example = scored.iloc[0]
display(Markdown(recommend_for_customer(example)['plain_language']))
display(campaign_summary(scored[scored['risk_category'] == 'High Risk']).head(10))
"""
)

md(
    """
## 8. Next steps

See `README.md` for deployment instructions, limitations and ideas for
improvement (e.g. time-based validation, campaign A/B tests, cost-sensitive
threshold optimisation).
"""
)

nb.cells = cells
nbf.write(nb, ROOT / "notebooks" / "churn_eda_and_modeling.ipynb")
print("Wrote notebooks/churn_eda_and_modeling.ipynb")
