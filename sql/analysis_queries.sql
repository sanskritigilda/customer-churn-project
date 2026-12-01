-- Named queries used by src/sql_analytics.py and the Streamlit dashboard.
-- Each section starts with "-- name: <query_name>".

-- name: overview_kpis
SELECT
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Churn = 1 THEN 1 ELSE 0 END) AS churned_customers,
    SUM(CASE WHEN Churn = 0 THEN 1 ELSE 0 END) AS retained_customers,
    ROUND(100.0 * SUM(CASE WHEN Churn = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(100.0 * SUM(CASE WHEN Churn = 0 THEN 1 ELSE 0 END) / COUNT(*), 2) AS retention_rate_pct,
    ROUND(SUM(MonthlyCharges), 2) AS total_mrr,
    ROUND(AVG(tenure), 1) AS avg_tenure_months,
    ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charges
FROM customers;

-- name: churn_by_contract
SELECT
    Contract,
    COUNT(*) AS customers,
    SUM(Churn) AS churned,
    ROUND(100.0 * AVG(Churn), 2) AS churn_rate_pct,
    ROUND(100.0 * (1 - AVG(Churn)), 2) AS retention_rate_pct,
    ROUND(SUM(MonthlyCharges), 2) AS monthly_revenue
FROM customers
GROUP BY Contract
ORDER BY churn_rate_pct DESC;

-- name: churn_by_payment_method
SELECT
    PaymentMethod,
    COUNT(*) AS customers,
    SUM(Churn) AS churned,
    ROUND(100.0 * AVG(Churn), 2) AS churn_rate_pct,
    ROUND(SUM(MonthlyCharges), 2) AS monthly_revenue
FROM customers
GROUP BY PaymentMethod
ORDER BY churn_rate_pct DESC;

-- name: churn_by_tenure_group
WITH bucketed AS (
    SELECT
        CASE
            WHEN tenure <= 6 THEN '0-6 months'
            WHEN tenure <= 12 THEN '7-12 months'
            WHEN tenure <= 24 THEN '13-24 months'
            WHEN tenure <= 48 THEN '25-48 months'
            ELSE '49-72 months'
        END AS tenure_group,
        Churn,
        MonthlyCharges
    FROM customers
)
SELECT
    tenure_group,
    COUNT(*) AS customers,
    SUM(Churn) AS churned,
    ROUND(100.0 * AVG(Churn), 2) AS churn_rate_pct,
    ROUND(SUM(MonthlyCharges), 2) AS monthly_revenue
FROM bucketed
GROUP BY tenure_group
ORDER BY
    CASE tenure_group
        WHEN '0-6 months' THEN 1
        WHEN '7-12 months' THEN 2
        WHEN '13-24 months' THEN 3
        WHEN '25-48 months' THEN 4
        ELSE 5
    END;

-- name: revenue_by_segment
SELECT
    Contract AS customer_segment,
    COUNT(*) AS customers,
    SUM(Churn) AS churned,
    ROUND(100.0 * AVG(Churn), 2) AS churn_rate_pct,
    ROUND(SUM(MonthlyCharges), 2) AS monthly_revenue,
    ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charge
FROM customers
GROUP BY Contract
ORDER BY monthly_revenue DESC;

-- name: high_charge_churners
SELECT
    customerID,
    tenure,
    Contract,
    PaymentMethod,
    MonthlyCharges,
    TotalCharges
FROM customers
WHERE MonthlyCharges >= 70 AND Churn = 1
ORDER BY MonthlyCharges DESC
LIMIT 100;

-- name: short_tenure_monthly_contracts
SELECT
    customerID,
    tenure,
    Contract,
    InternetService,
    MonthlyCharges,
    Churn
FROM customers
WHERE tenure <= 6 AND Contract = 'Month-to-month'
ORDER BY MonthlyCharges DESC;

-- name: segment_retention_ranking
WITH segment_stats AS (
    SELECT
        Contract,
        CASE WHEN tenure <= 12 THEN 'New (<=12m)' ELSE 'Established (>12m)' END AS tenure_band,
        COUNT(*) AS customers,
        AVG(1 - Churn) AS retention_rate
    FROM customers
    GROUP BY Contract, tenure_band
)
SELECT
    Contract,
    tenure_band,
    customers,
    ROUND(100.0 * retention_rate, 2) AS retention_rate_pct,
    RANK() OVER (ORDER BY retention_rate DESC) AS retention_rank
FROM segment_stats
ORDER BY retention_rank;

-- name: payment_method_churn_ranking
SELECT
    PaymentMethod,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(Churn), 2) AS churn_rate_pct,
    DENSE_RANK() OVER (ORDER BY AVG(Churn) DESC) AS churn_rank,
    ROUND(AVG(Churn) - (SELECT AVG(Churn) FROM customers), 4) AS lift_vs_overall
FROM customers
GROUP BY PaymentMethod
ORDER BY churn_rank;

-- name: monthly_charge_bands
SELECT
    CASE
        WHEN MonthlyCharges < 35 THEN 'Under $35'
        WHEN MonthlyCharges < 70 THEN '$35-$69'
        WHEN MonthlyCharges < 100 THEN '$70-$99'
        ELSE '$100+'
    END AS charge_band,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(Churn), 2) AS churn_rate_pct,
    ROUND(SUM(MonthlyCharges), 2) AS monthly_revenue
FROM customers
GROUP BY charge_band
ORDER BY MIN(MonthlyCharges);

-- name: revenue_by_risk_segment
SELECT
    p.risk_category,
    COUNT(*) AS customers,
    ROUND(AVG(p.churn_probability), 4) AS avg_churn_probability,
    ROUND(SUM(c.MonthlyCharges), 2) AS monthly_revenue,
    ROUND(SUM(p.expected_revenue_exposure), 2) AS expected_revenue_exposure
FROM customers c
JOIN predictions p ON c.customerID = p.customerID
GROUP BY p.risk_category
ORDER BY CASE p.risk_category
    WHEN 'High Risk' THEN 1
    WHEN 'Medium Risk' THEN 2
    ELSE 3 END;

-- name: top_high_risk_revenue
SELECT
    c.customerID,
    c.tenure,
    c.Contract,
    c.MonthlyCharges,
    p.churn_probability,
    p.risk_category,
    ROW_NUMBER() OVER (ORDER BY c.MonthlyCharges DESC) AS revenue_rank
FROM customers c
JOIN predictions p ON c.customerID = p.customerID
WHERE p.risk_category = 'High Risk'
ORDER BY c.MonthlyCharges DESC
LIMIT 50;

-- name: risk_contract_crosstab
SELECT
    p.risk_category,
    c.Contract,
    COUNT(*) AS customers,
    ROUND(SUM(c.MonthlyCharges), 2) AS monthly_revenue
FROM customers c
JOIN predictions p ON c.customerID = p.customerID
GROUP BY p.risk_category, c.Contract
ORDER BY
    CASE p.risk_category WHEN 'High Risk' THEN 1 WHEN 'Medium Risk' THEN 2 ELSE 3 END,
    customers DESC;
