"""
CrediScore AI — Model training, schema and evaluation (single source of truth).

Used by the one-off refit after localization (`python -m src.training`) and by the
app's self-healing fallback when a saved pipeline cannot be loaded (for example
after a scikit-learn version change). Hyperparameters are the project's originals.
"""

from __future__ import annotations

import json
import os
from datetime import datetime

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import NUMERICAL_FEATURES, CATEGORICAL_FEATURES, build_preprocessor

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "dataset/processed")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models/saved_models")
EVAL_JSON_PATH = os.path.join(PROJECT_ROOT, "reports/evaluation/test_evaluation_metrics.json")

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
}


def make_classifiers() -> dict:
    return {
        "Logistic Regression": LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }


def load_split():
    X_train = pd.read_csv(os.path.join(PROCESSED_DIR, "X_train.csv"), keep_default_na=False)
    X_test = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test.csv"), keep_default_na=False)
    y_train = pd.read_csv(os.path.join(PROCESSED_DIR, "y_train.csv"))["risk_target"]
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv"))["risk_target"]
    return X_train, X_test, y_train, y_test


def load_category_order(models_dir: str = MODELS_DIR) -> dict:
    with open(os.path.join(models_dir, "feature_schema.json")) as f:
        return json.load(f)["categorical_features"]


def fit_pipelines(X_train, y_train, categories: dict) -> dict:
    pipes = {}
    for name, clf in make_classifiers().items():
        pipe = Pipeline([("preprocessor", build_preprocessor(True, categories)), ("classifier", clf)])
        pipes[name] = pipe.fit(X_train, y_train)
    return pipes


def save_pipelines(pipes: dict, models_dir: str = MODELS_DIR) -> None:
    for name, pipe in pipes.items():
        joblib.dump(pipe, os.path.join(models_dir, MODEL_FILES[name]))


def build_schema(X_train: pd.DataFrame, categories: dict, preprocessor) -> dict:
    return {
        "numerical_features": {
            c: {
                "min": float(X_train[c].min()),
                "max": float(X_train[c].max()),
                "median": float(X_train[c].median()),
            }
            for c in NUMERICAL_FEATURES
        },
        "categorical_features": {c: list(categories[c]) for c in CATEGORICAL_FEATURES},
        "transformed_feature_count": len(preprocessor.get_feature_names_out()),
        "transformed_feature_names": preprocessor.get_feature_names_out().tolist(),
    }


def evaluate(pipes: dict, X_test, y_test) -> dict:
    out = {
        "test_samples": int(len(y_test)),
        "class_distribution": {
            "good_risk_0": int((y_test == 0).sum()),
            "bad_risk_1": int((y_test == 1).sum()),
        },
        "models": {},
    }
    for name in ("Logistic Regression", "Decision Tree", "Random Forest"):
        pipe = pipes[name]
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        out["models"][name] = {
            "model_file": MODEL_FILES[name],
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred)), 4),
            "recall": round(float(recall_score(y_test, pred)), 4),
            "f1_score": round(float(f1_score(y_test, pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, prob)), 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }
    return out


def main() -> None:
    X_train, X_test, y_train, y_test = load_split()
    categories = load_category_order()
    pipes = fit_pipelines(X_train, y_train, categories)
    save_pipelines(pipes)

    preprocessor = build_preprocessor(True, categories).fit(X_train)
    joblib.dump(preprocessor, os.path.join(MODELS_DIR, "preprocessor.joblib"))
    with open(os.path.join(MODELS_DIR, "feature_schema.json"), "w") as f:
        json.dump(build_schema(X_train, categories, preprocessor), f, indent=2, ensure_ascii=False)

    metrics = evaluate(pipes, X_test, y_test)
    metrics["generated_at"] = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    metrics["currency"] = "INR (credit_amount converted at 1 DM = ₹50)"
    with open(EVAL_JSON_PATH, "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    for name, m in metrics["models"].items():
        print(f"{name:<20} ROC-AUC {m['roc_auc']}  Recall {m['recall']}  Accuracy {m['accuracy']}")


if __name__ == "__main__":
    main()
