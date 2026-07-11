-- =====================================================================
-- 01_schema_and_load.sql
-- Compatible with: PostgreSQL 13+ and SQLite 3.35+
-- Purpose: Define normalized "raw transactional" tables that simulate
--          how churn data would actually live in a production OLTP
--          system (rather than one flat CSV), then load the IBM Telco
--          Customer Churn dataset into them.
--
-- NOTE ON REALISM: The public IBM Telco dataset ships as a single flat
-- CSV (7,043 rows). Real companies never store data this way — customer
-- attributes, subscription/service attributes, and billing history live
-- in separate normalized tables. This script "de-flattens" the source
-- CSV into three realistic tables so the project demonstrates genuine
-- SQL joins/aggregation skills rather than just reading a single file.
-- =====================================================================

DROP TABLE IF EXISTS billing;
DROP TABLE IF EXISTS subscriptions;
DROP TABLE IF EXISTS customers;

-- ---------------------------------------------------------------------
-- 1. CUSTOMERS: demographic / account-level attributes
-- ---------------------------------------------------------------------
CREATE TABLE customers (
    customer_id      VARCHAR(20) PRIMARY KEY,
    gender            VARCHAR(10),
    senior_citizen    SMALLINT,        -- 0 / 1
    partner           VARCHAR(3),      -- Yes / No
    dependents        VARCHAR(3)       -- Yes / No
);

-- ---------------------------------------------------------------------
-- 2. SUBSCRIPTIONS: service/contract attributes (one row per customer,
--    representing their current active service bundle)
-- ---------------------------------------------------------------------
CREATE TABLE subscriptions (
    subscription_id     INTEGER PRIMARY KEY,  -- SQLite: AUTOINCREMENT / Postgres: use SERIAL/GENERATED
    customer_id          VARCHAR(20) REFERENCES customers(customer_id),
    tenure_months         INTEGER,
    phone_service         VARCHAR(3),
    multiple_lines        VARCHAR(20),
    internet_service       VARCHAR(20),
    online_security        VARCHAR(20),
    online_backup           VARCHAR(20),
    device_protection        VARCHAR(20),
    tech_support               VARCHAR(20),
    streaming_tv                 VARCHAR(20),
    streaming_movies               VARCHAR(20),
    contract_type                     VARCHAR(20),  -- Month-to-month / One year / Two year
    paperless_billing                   VARCHAR(3),
    payment_method                        VARCHAR(30)
);

-- ---------------------------------------------------------------------
-- 3. BILLING: financial + churn outcome facts
--    In a real warehouse, churn_flag would come from a separate
--    "subscription_events" table (cancellation events). We keep a
--    denormalized flag here for simplicity but note the source.
-- ---------------------------------------------------------------------
CREATE TABLE billing (
    billing_id       INTEGER PRIMARY KEY,
    customer_id       VARCHAR(20) REFERENCES customers(customer_id),
    monthly_charges    NUMERIC(8,2),
    total_charges       NUMERIC(10,2),
    churn_flag             VARCHAR(3)   -- Yes / No  (sourced from cancellation events)
);

-- ---------------------------------------------------------------------
-- LOADING DATA
-- ---------------------------------------------------------------------
-- In practice you will load the raw Telco CSV (WA_Fn-UseC_-Telco-Customer-Churn.csv)
-- into a staging table `stg_telco_raw` first, then split it into the
-- three tables above. Example staging + split pattern:
--
-- Postgres:
--   CREATE TABLE stg_telco_raw (LIKE customers INCLUDING ALL); -- adjust columns as needed
--   \copy stg_telco_raw FROM 'WA_Fn-UseC_-Telco-Customer-Churn.csv' WITH (FORMAT csv, HEADER true);
--
-- SQLite (via CLI):
--   .mode csv
--   .import WA_Fn-UseC_-Telco-Customer-Churn.csv stg_telco_raw
--
-- Then populate the normalized tables from staging:

-- INSERT INTO customers (customer_id, gender, senior_citizen, partner, dependents)
-- SELECT customerID, gender, SeniorCitizen, Partner, Dependents FROM stg_telco_raw;

-- INSERT INTO subscriptions (customer_id, tenure_months, phone_service, multiple_lines,
--     internet_service, online_security, online_backup, device_protection, tech_support,
--     streaming_tv, streaming_movies, contract_type, paperless_billing, payment_method)
-- SELECT customerID, tenure, PhoneService, MultipleLines, InternetService, OnlineSecurity,
--     OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract,
--     PaperlessBilling, PaymentMethod
-- FROM stg_telco_raw;

-- INSERT INTO billing (customer_id, monthly_charges, total_charges, churn_flag)
-- SELECT customerID, MonthlyCharges,
--        NULLIF(TRIM(TotalCharges), '')::NUMERIC,   -- handles the 11 blank TotalCharges rows
--        Churn
-- FROM stg_telco_raw;

-- The Python pipeline (02_feature_engineering / notebook step 1) can also
-- do this split directly from the CSV using pandas + sqlite3 if you'd
-- rather not touch the CLI — see notebooks/churn_prediction_pipeline.py
