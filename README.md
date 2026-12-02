# Credit Risk Default Prediction

This project compares **Logistic Regression** and **Random Forest** models to predict borrower default risk and help decide whether to approve or reject a loan.

## Data & Feature Engineering
- Numeric missing values were imputed using the median, and binary missingness flags were created for high-risk variables (`CLAGE`, `NINQ`, `CLNO`) so missing data is not lost.
- Engineered financial and risk features such as `LTV`, `EQUITY`, `DEBTINC`, `DELINQ_RATIO`, `DEROG_RATIO`, and `RISK_SCORE`.

## Models & Results
- **Logistic Regression:** Achieved a ROC-AUC of ~0.82. It is less complex and easier to interpret (e.g., via odds ratios), making it useful for explainability and regulatory context.
- **Random Forest:** Achieved a higher ROC-AUC of ~0.91, offering stronger discrimination across decision thresholds.
- **Threshold Analysis:** Evaluated precision and recall across different cutoffs to balance catching defaults against rejecting good applicants.

## Limitations & Next Steps
- Due to SAS student version constraints, model exploration focused on Logistic Regression and Random Forest.
- Future work could test gradient boosting models (like XGBoost or LightGBM) and further threshold optimization aligned with business costs.

## Project Structure
- Report and SAS code scripts (data import, preprocessing, modelling, and evaluation).
