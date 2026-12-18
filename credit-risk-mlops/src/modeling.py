from __future__ import annotations
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_score, recall_score,
    f1_score, accuracy_score, brier_score_loss, confusion_matrix
)

def build_preprocessor(X):
    # Integer-coded nominal fields should not be treated as continuous quantities.
    categorical = [c for c in ["sex", "education", "marriage"] if c in X.columns]
    numeric = [c for c in X.select_dtypes(include=["number"]).columns if c not in categorical]
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    return ColumnTransformer([
        ("num", num_pipe, numeric),
        ("cat", cat_pipe, categorical)
    ], remainder="drop")

def build_models(X, random_state=42):
    prep = build_preprocessor(X)
    return {
        "logistic_regression": Pipeline([
            ("preprocess", prep),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced",
                                         C=1.0, random_state=random_state))
        ]),
        "random_forest": Pipeline([
            ("preprocess", build_preprocessor(X)),
            ("model", RandomForestClassifier(
                n_estimators=400, min_samples_leaf=10, max_features="sqrt",
                class_weight="balanced_subsample", n_jobs=-1,
                random_state=random_state
            ))
        ]),
        "hist_gradient_boosting": Pipeline([
            ("preprocess", build_preprocessor(X)),
            ("model", HistGradientBoostingClassifier(
                learning_rate=0.08, max_iter=250, max_leaf_nodes=15,
                l2_regularization=1.0, random_state=random_state
            ))
        ])
    }

def evaluate_probabilities(y_true, probabilities, threshold=0.5):
    pred = (np.asarray(probabilities) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0,1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "brier": float(brier_score_loss(y_true, probabilities)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
    }

def choose_threshold_by_cost(y_true, probabilities, cost_fp=1.0, cost_fn=5.0):
    """Illustrative cost minimization. Costs are assumptions, not observed money."""
    thresholds = np.linspace(0.05, 0.95, 181)
    rows = []
    y = np.asarray(y_true)
    p = np.asarray(probabilities)
    for t in thresholds:
        pred = (p >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
        total_cost = cost_fp * fp + cost_fn * fn
        rows.append((total_cost, t, fp, fn, tp, tn))
    best = min(rows, key=lambda r: r[0])
    return {"threshold": float(best[1]), "assumed_cost": float(best[0]),
            "fp": int(best[2]), "fn": int(best[3]), "tp": int(best[4]), "tn": int(best[5])}
