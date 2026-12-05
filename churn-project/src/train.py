"""
Steps 5-9: Split, imbalance handling, model training, evaluation,
threshold tuning, SHAP (churn factors), model save + customer scoring.

Run:  python src/train.py
"""
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, average_precision_score, f1_score,
    fbeta_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_val_score, train_test_split,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES, get_Xy, prepare_dataset  # noqa: E402
from src.retention import primary_action, risk_level  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
MODELS, REPORTS, DATA = ROOT / "models", ROOT / "reports", ROOT / "data"
RANDOM_STATE = 42
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def build_preprocessor():
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def make_pipe(clf, smote=False):
    steps = [("prep", build_preprocessor())]
    if smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def metrics_at(y_true, proba, thr):
    pred = (proba >= thr).astype(int)
    return {
        "threshold": round(float(thr), 3),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
    }


def main():
    # ---------------- Step 2-4: data ----------------
    df = prepare_dataset()
    X, y = get_Xy(df)
    pos_weight = (y == 0).sum() / (y == 1).sum()
    log(f"Data ready: {X.shape}, churn rate = {y.mean():.3f}")

    # ---------------- Step 5: split ----------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # ---------------- Step 6: models ----------------
    candidates = {
        "Logistic Regression": make_pipe(
            LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Random Forest": make_pipe(
            RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
                                   random_state=RANDOM_STATE, n_jobs=-1)),
        "XGBoost": make_pipe(
            XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="logloss",
                          random_state=RANDOM_STATE, n_jobs=-1)),
        "XGBoost + SMOTE": make_pipe(
            XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1),
            smote=True),
    }

    # ---------------- Step 7: compare ----------------
    rows, fitted = [], {}
    for name, pipe in candidates.items():
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        m = metrics_at(y_test, pipe.predict_proba(X_test)[:, 1], 0.5)
        rows.append({"model": name, "cv_roc_auc": cv_auc, **m})
        log(f"{name:22s} CV AUC={cv_auc:.4f} | test recall={m['recall']:.3f} AUC={m['roc_auc']:.3f}")
    comparison = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False).reset_index(drop=True)
    best_name = comparison.loc[0, "model"]
    log(f"Best model by CV ROC-AUC: {best_name}")

    # ROC curves of all models
    plt.figure(figsize=(6, 5))
    for name, pipe in fitted.items():
        fpr, tpr, _ = roc_curve(y_test, pipe.predict_proba(X_test)[:, 1])
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1]):.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title("ROC curves (test set)")
    plt.legend(loc="lower right"); plt.tight_layout(); plt.savefig(REPORTS / "roc_curves.png", dpi=150); plt.close()

    # ---------------- Hyperparameter tuning of best model ----------------
    param_space = {
        "Logistic Regression": {"clf__C": loguniform(1e-2, 1e1)},
        "Random Forest": {
            "clf__n_estimators": [200, 300, 400], "clf__max_depth": [6, 8, 12, None],
            "clf__min_samples_leaf": [3, 5, 10, 20], "clf__max_features": ["sqrt", 0.3],
        },
        "XGBoost": {
            "clf__n_estimators": [150, 250, 400], "clf__max_depth": [2, 3, 4, 5],
            "clf__learning_rate": [0.02, 0.05, 0.1], "clf__subsample": [0.7, 0.85, 1.0],
            "clf__colsample_bytree": [0.6, 0.8, 1.0], "clf__min_child_weight": [1, 3, 5],
        },
    }
    param_space["XGBoost + SMOTE"] = param_space["XGBoost"]
    search = RandomizedSearchCV(
        clone(candidates[best_name]), param_space[best_name], n_iter=12 if best_name != "Logistic Regression" else 10,
        scoring="roc_auc", cv=cv, random_state=RANDOM_STATE, n_jobs=1,
    )
    search.fit(X_train, y_train)
    tuned = search.best_estimator_
    log(f"Tuned {best_name}: CV AUC {search.best_score_:.4f} | params={search.best_params_}")

    # ---------------- Calibration (taaki probability asli probability ho) ----------------
    calibrated = CalibratedClassifierCV(tuned, method="sigmoid", cv=5)

    # ---------------- Threshold tuning (recall ko zyada weight) ----------------
    oof = cross_val_predict(clone(calibrated), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    grid = np.arange(0.10, 0.80, 0.01)
    scores = [fbeta_score(y_train, (oof >= t).astype(int), beta=1.5) for t in grid]
    threshold = float(grid[int(np.argmax(scores))])
    log(f"Best threshold (F1.5 on out-of-fold train preds): {threshold:.2f}")

    calibrated.fit(X_train, y_train)
    test_proba = calibrated.predict_proba(X_test)[:, 1]
    final_default = metrics_at(y_test, test_proba, 0.5)
    final_tuned = metrics_at(y_test, test_proba, threshold)
    log(f"TEST @0.50  : {final_default}")
    log(f"TEST @{threshold:.2f}: {final_tuned}")

    # Confusion matrix + PR curve
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, (test_proba >= threshold).astype(int), display_labels=["Stay", "Churn"], cmap="Blues", ax=ax[0])
    ax[0].set_title(f"Confusion matrix (threshold={threshold:.2f})")
    prec, rec, _ = precision_recall_curve(y_test, test_proba)
    ax[1].plot(rec, prec); ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision")
    ax[1].set_title(f"Precision-Recall curve (AP={average_precision_score(y_test, test_proba):.3f})")
    plt.tight_layout(); plt.savefig(REPORTS / "confusion_pr.png", dpi=150); plt.close()

    # ---------------- Step 8: churn factors (SHAP) ----------------
    prep = tuned.named_steps["prep"]
    clf = tuned.named_steps["clf"]
    Xt_test = prep.transform(X_test)
    feat_names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    sample = pd.DataFrame(Xt_test, columns=feat_names)
    if isinstance(clf, LogisticRegression):
        explainer = shap.LinearExplainer(clf, prep.transform(X_train))
        sv = explainer.shap_values(sample)
    else:
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(sample)
    sv = np.array(sv)
    if sv.ndim == 3:  # (n, features, classes) ya (classes, n, features)
        sv = sv[:, :, 1] if sv.shape[2] == 2 else sv[1]

    plt.figure()
    shap.summary_plot(sv, sample, max_display=15, show=False)
    plt.tight_layout(); plt.savefig(REPORTS / "shap_summary.png", dpi=150, bbox_inches="tight"); plt.close()

    def original_col(feature):
        if feature in NUMERIC_FEATURES:
            return feature
        matches = [c for c in CATEGORICAL_FEATURES if feature.startswith(c + "_")]
        return max(matches, key=len) if matches else feature

    shap_df = pd.DataFrame({
        "feature": feat_names,
        "mean_abs_shap": np.abs(sv).mean(axis=0),
        "direction_corr": [
            np.corrcoef(sample[f], sv[:, i])[0, 1] if sample[f].std() > 0 else 0.0
            for i, f in enumerate(feat_names)
        ],
    })
    shap_df["original_feature"] = shap_df["feature"].map(original_col)
    shap_df["direction"] = np.where(shap_df["direction_corr"] >= 0, "increases churn", "reduces churn")
    shap_df = shap_df.sort_values("mean_abs_shap", ascending=False)
    shap_df.to_csv(REPORTS / "shap_feature_importance.csv", index=False)
    grouped = shap_df.groupby("original_feature", as_index=False)["mean_abs_shap"].sum() \
        .sort_values("mean_abs_shap", ascending=False)
    grouped.to_csv(REPORTS / "shap_grouped_importance.csv", index=False)
    plt.figure(figsize=(7, 5))
    top = grouped.head(12).iloc[::-1]
    plt.barh(top["original_feature"], top["mean_abs_shap"], color="#4C78A8")
    plt.xlabel("Mean |SHAP value|"); plt.title("Top churn drivers"); plt.tight_layout()
    plt.savefig(REPORTS / "top_churn_drivers.png", dpi=150); plt.close()
    log("Top drivers: " + ", ".join(grouped["original_feature"].head(6)))

    # ---------------- Step 9: final model save ----------------
    final_model = clone(calibrated).fit(X, y)  # deployment ke liye poore data pe refit
    joblib.dump(final_model, MODELS / "churn_model.pkl")

    # Har customer ka out-of-fold (honest) churn probability
    oof_all = cross_val_predict(clone(calibrated), X, y, cv=cv, method="predict_proba")[:, 1]
    scored = df.copy()
    scored["churn_proba"] = oof_all
    scored["risk_level"] = [risk_level(p, threshold) for p in oof_all]
    scored["revenue_at_risk"] = scored["churn_proba"] * scored["MonthlyCharges"]
    scored["recommended_action"] = scored.apply(primary_action, axis=1)
    scored.to_csv(DATA / "scored_customers.csv", index=False)
    log(f"Risk levels:\n{scored['risk_level'].value_counts().to_string()}")

    meta = {
        "best_model": best_name,
        "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()},
        "threshold": threshold,
        "test_metrics_default_0.5": final_default,
        "test_metrics_tuned_threshold": final_tuned,
        "model_comparison": comparison.round(4).to_dict(orient="records"),
        "n_customers": int(len(df)),
        "churn_rate": float(y.mean()),
    }
    (MODELS / "metadata.json").write_text(json.dumps(meta, indent=2, default=float))
    log("Done. Saved: models/churn_model.pkl, models/metadata.json, data/scored_customers.csv, reports/*.png")


if __name__ == "__main__":
    main()
