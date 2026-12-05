"""
Step 2 + 4: Data loading, cleaning and feature engineering.
Ye module train.py aur dashboard (app.py) dono use karte hain,
taaki training aur prediction me same logic chale.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"

ADDON_COLS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "avg_monthly_spend", "num_services"]

CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "tenure_group", "is_autopay",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Missing values, data types, duplicates, target encoding."""
    df = df.copy()

    # TotalCharges me kuch rows me khali string (" ") hoti hai -> ye wo customers hain jinka tenure = 0 (bilkul naye).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # SeniorCitizen 0/1 hai -> readable Yes/No bana do (baaki columns bhi Yes/No hain)
    if df["SeniorCitizen"].dtype != object and str(df["SeniorCitizen"].dtype) != "str":
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    if "customerID" in df.columns:
        df = df.drop_duplicates(subset="customerID")

    if "Churn" in df.columns and df["Churn"].dtype != "int64":
        df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)

    return df.reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Naye features banao jo model ko help karte hain."""
    df = df.copy()

    # 1) Tenure ko groups me todo
    bins = [-1, 12, 24, 48, 72, np.inf]
    labels = ["0-12m", "13-24m", "25-48m", "49-72m", "73m+"]
    df["tenure_group"] = pd.cut(df["tenure"], bins=bins, labels=labels).astype(str)

    # 2) Customer ka average monthly kharcha
    df["avg_monthly_spend"] = df["TotalCharges"] / df["tenure"].clip(lower=1)

    # 3) Kitni services le rakhi hain
    n = (df[ADDON_COLS] == "Yes").sum(axis=1)
    n += (df["PhoneService"] == "Yes").astype(int)
    n += (df["InternetService"] != "No").astype(int)
    df["num_services"] = n

    # 4) Auto-pay ya manual payment
    df["is_autopay"] = np.where(df["PaymentMethod"].str.contains("automatic", case=False), "Yes", "No")

    return df


def get_Xy(df: pd.DataFrame):
    """Clean + feature-engineered df se X, y nikalo."""
    X = df[FEATURES].copy()
    y = df["Churn"].astype(int) if "Churn" in df.columns else None
    return X, y


def prepare_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Raw csv -> cleaned + engineered dataframe (customerID aur Churn ke saath)."""
    return add_features(clean(load_raw(path)))
