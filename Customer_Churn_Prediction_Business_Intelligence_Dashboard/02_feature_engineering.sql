-- =====================================================================
-- 02_feature_engineering.sql
-- Compatible with: PostgreSQL 13+ and SQLite 3.35+
-- Purpose: Join the normalized customers / subscriptions / billing
--          tables into a single WIDE feature table ready for modeling,
--          with SQL-native feature engineering applied.
-- =====================================================================

DROP TABLE IF EXISTS churn_feature_table;

CREATE TABLE churn_feature_table AS
SELECT
    c.customer_id,
    c.gender,
    c.senior_citizen,
    c.partner,
    c.dependents,

    s.tenure_months,
    s.phone_service,
    s.multiple_lines,
    s.internet_service,
    s.online_security,
    s.online_backup,
    s.device_protection,
    s.tech_support,
    s.streaming_tv,
    s.streaming_movies,
    s.contract_type,
    s.paperless_billing,
    s.payment_method,

    b.monthly_charges,
    b.total_charges,
    b.churn_flag,

    -- ---------------- Engineered Features ----------------

    -- 1. Tenure grouping: bucket raw months into lifecycle stages.
    --    New customers (0-12mo) are historically the highest-risk
    --    segment in telco churn, so this feature is high-signal.
    CASE
        WHEN s.tenure_months <= 12 THEN '0-1yr'
        WHEN s.tenure_months <= 24 THEN '1-2yr'
        WHEN s.tenure_months <= 48 THEN '2-4yr'
        WHEN s.tenure_months <= 60 THEN '4-5yr'
        ELSE '5yr+'
    END AS tenure_group,

    -- 2. Average monthly spend, computed from cumulative total_charges
    --    rather than the point-in-time monthly_charges snapshot.
    --    Guards against divide-by-zero for tenure = 0 customers.
    ROUND(
        b.total_charges / NULLIF(s.tenure_months, 0), 2
    ) AS avg_monthly_spend,

    -- 3. Count of add-on services subscribed (security, backup, device
    --    protection, tech support, streaming TV, streaming movies).
    --    A common finding: customers with fewer add-ons churn more,
    --    because they have less "switching friction."
    (
        (CASE WHEN s.online_security   = 'Yes' THEN 1 ELSE 0 END) +
        (CASE WHEN s.online_backup     = 'Yes' THEN 1 ELSE 0 END) +
        (CASE WHEN s.device_protection = 'Yes' THEN 1 ELSE 0 END) +
        (CASE WHEN s.tech_support      = 'Yes' THEN 1 ELSE 0 END) +
        (CASE WHEN s.streaming_tv      = 'Yes' THEN 1 ELSE 0 END) +
        (CASE WHEN s.streaming_movies  = 'Yes' THEN 1 ELSE 0 END)
    ) AS num_addon_services,

    -- 4. Flag for high-risk contract type (month-to-month has no
    --    lock-in, historically the single strongest churn driver).
    CASE WHEN s.contract_type = 'Month-to-month' THEN 1 ELSE 0 END AS is_month_to_month,

    -- 5. Flag for high-risk payment method (electronic check requires
    --    active customer action each month vs. autopay methods).
    CASE WHEN s.payment_method = 'Electronic check' THEN 1 ELSE 0 END AS is_manual_payment,

    -- 6. Spend-to-tenure ratio bucket: is this customer paying above
    --    or below the average rate for their tenure group? (computed
    --    downstream in Python against cohort means, this SQL layer
    --    just exposes the raw components).
    b.monthly_charges - ROUND(b.total_charges / NULLIF(s.tenure_months, 0), 2) AS spend_deviation

FROM customers c
JOIN subscriptions s ON c.customer_id = s.customer_id
JOIN billing b        ON c.customer_id = b.customer_id;


-- ---------------------------------------------------------------------
-- Sanity check / summary query — churn rate by engineered tenure group
-- and contract type, useful as a first BI sanity check before modeling
-- ---------------------------------------------------------------------
SELECT
    tenure_group,
    contract_type,
    COUNT(*)                                                      AS num_customers,
    SUM(CASE WHEN churn_flag = 'Yes' THEN 1 ELSE 0 END)           AS num_churned,
    ROUND(
        100.0 * SUM(CASE WHEN churn_flag = 'Yes' THEN 1 ELSE 0 END)
        / COUNT(*), 1
    )                                                              AS churn_rate_pct,
    ROUND(AVG(avg_monthly_spend), 2)                               AS avg_monthly_spend
FROM churn_feature_table
GROUP BY tenure_group, contract_type
ORDER BY churn_rate_pct DESC;

-- This churn_feature_table is what you export to CSV and load into the
-- Python notebook as the modeling dataset (see notebooks/churn_prediction_pipeline.py).
-- Postgres:  \copy (SELECT * FROM churn_feature_table) TO 'churn_feature_table.csv' WITH CSV HEADER;
-- SQLite:    .headers on / .mode csv / .output churn_feature_table.csv / SELECT * FROM churn_feature_table;
