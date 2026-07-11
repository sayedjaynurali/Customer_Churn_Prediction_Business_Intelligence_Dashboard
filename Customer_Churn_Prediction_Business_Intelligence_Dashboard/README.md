# Customer Churn Prediction & Retention Analytics

End-to-end churn analytics project: SQL feature engineering → ML
classification (Logistic Regression / Random Forest / XGBoost) →
interactive Power BI dashboard translating model output into retention
recommendations.

## Business problem

Subscription/telecom businesses lose recurring revenue every time a
customer cancels. Acquiring a new customer typically costs far more
than retaining an existing one, so identifying *which* customers are
likely to churn — and *why* — lets a retention team intervene before
the cancellation happens, rather than reacting after the fact. This
project builds that prediction layer and a decision-support dashboard
on top of it, using the IBM Telco Customer Churn dataset (7,043
customers) as a stand-in for a production customer base.

## Methodology

1. **Data engineering (SQL)** — Raw customer/subscription/billing data
   modeled as three normalized tables (mirroring how this data would
   actually live in a production OLTP system), joined and aggregated
   into a single wide feature table with engineered features: tenure
   grouping, average monthly spend, add-on service count, contract-risk
   and payment-risk flags. See [`sql/`](sql/).
2. **Modeling (Python)** — Logistic Regression, Random Forest, and
   XGBoost classifiers trained on the engineered feature set. Class
   imbalance (~27% churn rate) is addressed with SMOTE oversampling
   inside the training fold (never applied to the test set, to avoid
   leakage), with `scale_pos_weight` as an additional lever for
   XGBoost. Hyperparameters tuned via `GridSearchCV`. See
   [`notebooks/churn_prediction_pipeline.py`](notebooks/churn_prediction_pipeline.py).
3. **Business intelligence (Power BI)** — Model predictions and
   probabilities exported to CSV and visualized in an interactive
   dashboard: churn rate, revenue at risk, top churn drivers, and a
   filterable, action-tagged customer risk list. See
   [`powerbi/dashboard_blueprint.md`](powerbi/dashboard_blueprint.md).

## Results

| Model | Accuracy | F1 (churn class) | F1 (weighted) | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | *fill in from your run* | | | |
| Random Forest | | | | |
| XGBoost (tuned) | | | | |

> **On metric reporting:** run the notebook and fill this table in with
> your actual numbers — don't copy example figures. Be specific about
> *which* F1 you're citing (minority-class vs. weighted-average vs.
> macro-average); weighted/macro F1 in the low-to-mid 0.80s is
> realistic and defensible for a well-tuned model on this dataset,
> while minority-class F1 above 0.80 is a strong result worth
> highlighting if you achieve it after tuning.

**Top 5 churn drivers** (from XGBoost feature importance — update with
your actual top 5 after running the notebook):
1. Contract type (month-to-month)
2. Tenure
3. Internet service type (fiber optic)
4. Monthly charges
5. Payment method (electronic check)

## Business impact

The dashboard models a **Saved Revenue** scenario: if a retention team
targets the customers the model flags as high-risk with interventions
that recover an assumed 12% of their at-risk revenue, the projected
annualized revenue saved is calculated live in Power BI.

**Important caveat, stated here deliberately for transparency:** the
12% figure is a *modeled assumption*, not a measured result from a
deployed A/B-tested campaign — this project doesn't have live
intervention data to validate an actual recovery rate against. It's a
reasonable, commonly-used planning assumption (retention campaigns in
telecom/subscription businesses typically report save rates in the
10-20% range on targeted at-risk segments), but frame it as a
*projection under a stated assumption* rather than an achieved outcome
— that framing is exactly what "projected to reduce" on a resume
should mean, and it's more credible in an interview than presenting it
as a validated result.

## Repository structure

```
├── sql/
│   ├── 01_schema_and_load.sql        # normalized table schema + load pattern
│   └── 02_feature_engineering.sql    # joins + engineered feature table
├── notebooks/
│   └── churn_prediction_pipeline.py  # full ML pipeline (jupytext format)
├── powerbi/
│   └── dashboard_blueprint.md        # DAX measures + page-by-page layout guide
├── data/                             # (gitignored) place raw CSV here
├── outputs/                          # (gitignored) model outputs land here
└── README.md
```

## Reproducing this project

1. **Get the data.** Download the IBM Telco Customer Churn dataset
   (`WA_Fn-UseC_-Telco-Customer-Churn.csv`, 7,043 rows) from
   [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
   and place it in `data/`.
2. **(Optional) Run the SQL pipeline.** Load the CSV into a
   PostgreSQL or SQLite database, run `sql/01_schema_and_load.sql`
   then `sql/02_feature_engineering.sql` to reproduce the SQL feature
   engineering layer. Export `churn_feature_table` to CSV if you want
   the Python notebook to consume the SQL output instead of the raw
   file directly.
3. **Set up the Python environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   pip install pandas numpy scikit-learn xgboost imbalanced-learn matplotlib seaborn jupyter jupytext
   ```
4. **Run the notebook.**
   ```bash
   jupytext --to notebook notebooks/churn_prediction_pipeline.py
   jupyter notebook notebooks/churn_prediction_pipeline.ipynb
   ```
   Run all cells. This produces `churn_predictions_for_BI.csv`,
   `model_comparison_results.csv`, `confusion_matrix.png`, and
   `top5_feature_importance.png` in the working directory.
5. **Build the Power BI dashboard.** Open Power BI Desktop, load
   `churn_predictions_for_BI.csv`, and follow
   [`powerbi/dashboard_blueprint.md`](powerbi/dashboard_blueprint.md)
   step by step to add the DAX measures and build each page.

## Tech stack

Python (pandas, scikit-learn, XGBoost, imbalanced-learn), SQL
(PostgreSQL/SQLite), Power BI (DAX), Jupyter.

## License

MIT — see `LICENSE`. Dataset is IBM's publicly released sample Telco
Customer Churn dataset, used here for educational/portfolio purposes.
