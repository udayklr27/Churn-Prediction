# Customer Churn Prediction & Retention Dashboard

ML-based project jo predict karta hai ki **kaun se customers churn karenge**, **kyun** karenge (SHAP se key factors),
aur ek **interactive Streamlit dashboard** me insights + retention strategies deta hai.

**Dataset:** IBM Telco Customer Churn (7,043 customers, 21 columns, churn rate ~26.5%)

## Results (20% hold-out test set)

| Metric | Value |
|---|---|
| Final model | XGBoost (tuned, probability-calibrated) |
| ROC-AUC | 0.845 |
| Recall (churners pakde) | 82% |
| Precision | 48% |
| F1 | 0.605 |
| Decision threshold | 0.20 (recall ki taraf tuned) |

Model comparison (5-fold CV ROC-AUC): XGBoost 0.847, Logistic Regression 0.846, XGBoost+SMOTE 0.845, Random Forest 0.844.
Saare models ka score kareeb-kareeb same hai, jo Telco dataset ke liye normal hai.

## Key findings

- **Month-to-month** contract: 43% churn vs two-year: 3%
- Pehle **12 mahine** me churn ~47%, tenure badhne par girta hai
- **Fiber optic** (42%) aur **Electronic check** payers (45%) zyada risk me
- Tech Support / Online Security na lene walo ka churn ~42% vs lene walo ka ~15%
- Top SHAP drivers: Contract, tenure, InternetService, OnlineSecurity, PaymentMethod, TechSupport

## Project structure

```
churn-project/
├── data/            Telco-Customer-Churn.csv, scored_customers.csv (train.py banata hai)
├── notebooks/       01_eda.ipynb
├── src/             preprocessing.py, train.py, retention.py
├── models/          churn_model.pkl, metadata.json (train.py banata hai)
├── reports/         ROC curves, confusion matrix, SHAP plots
├── app/             app.py (Streamlit dashboard)
└── requirements.txt
```

## Run kaise karein (Windows)

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

python src/train.py          # model train + save (~1 minute)
streamlit run app/app.py     # dashboard
```

EDA dekhne ke liye VS Code me `notebooks/01_eda.ipynb` kholo.

## Pipeline

1. **Cleaning:** `TotalCharges` ko numeric banaya (11 blank rows = tenure 0 customers), target encode kiya
2. **Feature engineering:** `tenure_group`, `avg_monthly_spend`, `num_services`, `is_autopay`
3. **Split:** 80/20 stratified; scaling + one-hot encoding Pipeline ke andar (data leakage nahi)
4. **Imbalance:** `class_weight` / `scale_pos_weight`, aur SMOTE variant compare kiya
5. **Models:** Logistic Regression, Random Forest, XGBoost, XGBoost+SMOTE, 5-fold CV
6. **Tuning:** best model pe RandomizedSearchCV
7. **Calibration:** sigmoid calibration, taaki probability asli churn probability ho (revenue-at-risk ke liye zaruri)
8. **Threshold tuning:** F-beta (beta=1.5) out-of-fold predictions pe, test set pe nahi
9. **Explainability:** SHAP (global importance + direction)
10. **Dashboard:** Overview, Explore, Churn Factors, Predict a Customer, High-Risk list (CSV download), Retention Playbook + ROI simulator

## Retention strategies (data se nikli)

| Segment | Strategy |
|---|---|
| Month-to-month | 1-2 saal ke contract pe discount |
| Naye customers (0-12m) | Onboarding calls, welcome offer |
| Fiber optic + high bill | Loyalty discount, bundle pricing |
| Electronic check | Auto-pay incentive |
| No Tech Support / Security | Free 3-month trial |
| Senior citizens | Simple plan, dedicated helpline |

## Limitations / future work

- Dataset ek snapshot hai (time series nahi), isliye "kab" churn hoga ye predict nahi karte
- Retention actions rule-based hain; asli campaign data milne par **uplift modeling** se measure karna chahiye
- Next: FastAPI endpoint, MLflow tracking, Streamlit Cloud deployment, customer-wise SHAP explanation
