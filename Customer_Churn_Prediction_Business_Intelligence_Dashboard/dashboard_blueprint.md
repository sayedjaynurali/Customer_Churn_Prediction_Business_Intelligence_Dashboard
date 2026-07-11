# Power BI Dashboard Blueprint — Churn Retention Insights

Data source: `churn_predictions_for_BI.csv` (exported at the end of the
notebook). Import via **Get Data → Text/CSV**.

## 1. Data model setup

1. Load `churn_predictions_for_BI.csv` as table `Churn`.
2. Set data types: `churn_probability` → Decimal Number, `predicted_churn`
   / `actual_churn` → Whole Number, `MonthlyCharges`/`TotalCharges` → Fixed
   Decimal Number.
3. Create a disconnected **Risk Tier** table (New Table, not related to
   `Churn`) so you can slice by risk band without altering row context:
   ```
   RiskTier = DATATABLE(
       "Tier", STRING, "MinProb", DOUBLE, "MaxProb", DOUBLE,
       {
           {"Low",    0.0, 0.3},
           {"Medium", 0.3, 0.7},
           {"High",   0.7, 1.0}
       }
   )
   ```
4. Add a calculated column on `Churn` to bucket each row into a tier
   (simpler alternative to the disconnected table if you don't need a
   slicer on tier boundaries):
   ```
   RiskTierLabel =
   SWITCH(
       TRUE(),
       Churn[churn_probability] >= 0.7, "High Risk",
       Churn[churn_probability] >= 0.3, "Medium Risk",
       "Low Risk"
   )
   ```

## 2. Core DAX measures

```DAX
-- Total customers in the (test-set) view
Total Customers = COUNTROWS(Churn)

-- Actual churn rate (ground truth, from the held-out test set)
Actual Churn Rate =
DIVIDE(
    CALCULATE(COUNTROWS(Churn), Churn[actual_churn] = 1),
    [Total Customers]
)

-- Model-predicted churn rate
Predicted Churn Rate =
DIVIDE(
    CALCULATE(COUNTROWS(Churn), Churn[predicted_churn] = 1),
    [Total Customers]
)

-- Total Revenue at Risk: annualized monthly revenue tied to customers
-- the model flags as likely to churn
Total Revenue at Risk =
CALCULATE(
    SUMX(Churn, Churn[MonthlyCharges] * 12),
    Churn[predicted_churn] = 1
)

-- Model precision on churn class (sanity-check measure, useful on a
-- "model performance" page of the dashboard)
Model Precision (Churn) =
DIVIDE(
    CALCULATE(COUNTROWS(Churn), Churn[predicted_churn] = 1, Churn[actual_churn] = 1),
    CALCULATE(COUNTROWS(Churn), Churn[predicted_churn] = 1)
)

Model Recall (Churn) =
DIVIDE(
    CALCULATE(COUNTROWS(Churn), Churn[predicted_churn] = 1, Churn[actual_churn] = 1),
    CALCULATE(COUNTROWS(Churn), Churn[actual_churn] = 1)
)

-- "Saved Revenue": a SIMULATED business-impact measure. It is NOT a
-- measured outcome (we have no A/B test of an actual retention
-- campaign) — it models the assumption that a targeted retention
-- program, informed by these predictions, recovers 12% of revenue
-- that would otherwise have been lost to churn. Document this
-- assumption explicitly in the README/dashboard footnote.
Assumed Intervention Effectiveness = 0.12   -- parameter, easy to change in one place

Saved Revenue =
[Total Revenue at Risk] * [Assumed Intervention Effectiveness]

-- Net Revenue at Risk after intervention (what's left exposed)
Remaining Revenue at Risk =
[Total Revenue at Risk] - [Saved Revenue]
```

## 3. Page layout

**Page 1 — Executive Summary**
- KPI cards (top row): `Total Customers`, `Actual Churn Rate`,
  `Total Revenue at Risk`, `Saved Revenue` (use a card visual with a
  contrasting accent color for Saved Revenue to make the "value add"
  visually obvious).
- Donut/gauge chart: `Predicted Churn Rate` vs `Actual Churn Rate` side
  by side, to visually validate model calibration.
- Waterfall chart: Total Revenue at Risk → minus Saved Revenue →
  Remaining Revenue at Risk. This is the single visual that best tells
  the "here's the financial story" narrative for recruiters/interviewers.

**Page 2 — Top Churn Drivers**
- Horizontal bar chart of the top 5 feature importances (import
  `top5_feature_importance.png` from the notebook as an image, OR
  recreate natively: bring in `model_comparison_results.csv` /a small
  manually-entered table of the 5 features + importance scores exported
  from Python, and build a real Power BI bar chart so it's interactive).
- Below it, a set of small multiples / clustered bar charts showing
  churn rate split by each of the top drivers (e.g., churn rate by
  `Contract` type, by `tenure_group`, by `InternetService`) — this
  turns "the model says X matters" into "here's what X looks like."

**Page 3 — Customer Risk List (actionable)**
- Table visual: `customer_id`-equivalent index, `churn_probability`,
  `RiskTierLabel`, `recommended_action`, `MonthlyCharges`, `Contract`,
  `tenure`. Conditional formatting (color scale) on `churn_probability`.
- Slicers: `RiskTierLabel`, `Contract`, `InternetService`,
  `tenure_group` — lets a "retention team" persona filter down to a
  specific actionable customer list.
- A card showing count of customers in the currently filtered
  "Immediate outreach — high risk" bucket.

**Page 4 — Model Performance (technical appendix)**
- Bar chart comparing accuracy / F1 across Logistic Regression, Random
  Forest, XGBoost (from `model_comparison_results.csv`).
- Confusion matrix image (`confusion_matrix.png`) imported as a picture
  visual.
- Text box documenting the SMOTE approach and metric definitions, so a
  non-technical stakeholder reviewing the dashboard understands what
  "F1" and "precision/recall" mean in this context.

## 4. Design notes
- Use a consistent 2-3 color palette (e.g., neutral gray + one alert
  red for risk + one accent green for "saved revenue") — avoid Power
  BI's default rainbow palette, it reads as unpolished.
- Add a small footnote text box on Page 1: *"Saved Revenue is a modeled
  estimate assuming a 12% churn-reduction effectiveness for retention
  interventions targeting model-flagged customers; it is not a measured
  outcome from a live campaign."* This single sentence is what makes
  the 12% claim defensible in an interview.
