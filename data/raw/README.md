# Raw dataset

Place the **IBM Telco Customer Churn** CSV in this folder as
`Telco-Customer-Churn.csv` (already downloaded for this project).

## Source

- IBM watsonx / ICP4D sample dataset (7,043 rows, 21 columns):
  https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv
- Direct download:
  https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

## Download manually

```powershell
python -c "import urllib.request; urllib.request.urlretrieve('https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv', 'data/raw/Telco-Customer-Churn.csv')"
```

The file is included in the repository so the Streamlit app can run on
Streamlit Community Cloud without a manual upload step. It contains
**anonymised sample data** — the churn outcomes are historical, while risk
scores produced by this project are model estimates, not measured outcomes.
