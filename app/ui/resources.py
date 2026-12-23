"""
CrediScore AI — Cached access to the existing backend (models, explainers, data, DB).

Moved unchanged from the original app/streamlit_app.py so every page shares one copy,
including the scikit-learn version-mismatch rebuild fallback used on Streamlit Cloud.
"""

import os
import json

import joblib
import pandas as pd
import streamlit as st

from src.prediction import CreditRiskPredictor, MODEL_REGISTRY
from src.explainability import CreditRiskExplainer
from src.database import PredictionDatabase

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models/saved_models")
RAW_CSV_PATH = os.path.join(PROJECT_ROOT, "dataset/raw/german_credit_raw.csv")
TRAIN_CSV_PATH = os.path.join(PROJECT_ROOT, "dataset/processed/X_train.csv")
TEST_CSV_PATH = os.path.join(PROJECT_ROOT, "dataset/processed/X_test.csv")
EVAL_JSON_PATH = os.path.join(PROJECT_ROOT, "reports/evaluation/test_evaluation_metrics.json")
DB_PATH = os.path.join(PROJECT_ROOT, "database/predictions.db")
VIS_DIR = os.path.join(PROJECT_ROOT, "assets/visualisations")


@st.cache_resource(show_spinner="Loading machine learning models…")
def load_resources():
    X_train = pd.read_csv(TRAIN_CSV_PATH, keep_default_na=False)
    y_train = pd.read_csv(os.path.join(PROJECT_ROOT, 'dataset/processed/y_train.csv'))['risk_target']

    # Verify saved models match the server's scikit-learn version; re-fit in ~1s if mismatched
    try:
        for fname in MODEL_REGISTRY.values():
            joblib.load(os.path.join(MODELS_DIR, fname))
    except Exception:
        from sklearn.pipeline import Pipeline
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.ensemble import RandomForestClassifier
        from src.preprocessing import build_preprocessor

        clfs = {
            'logistic_regression.joblib': LogisticRegression(C=0.5, class_weight='balanced', max_iter=1000, random_state=42),
            'decision_tree.joblib': DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, class_weight='balanced', random_state=42),
            'random_forest.joblib': RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5, class_weight='balanced', random_state=42, n_jobs=-1),
        }
        for fname, clf in clfs.items():
            pipe = Pipeline([('preprocessor', build_preprocessor(True)), ('classifier', clf)])
            pipe.fit(X_train, y_train)
            joblib.dump(pipe, os.path.join(MODELS_DIR, fname))

    predictor = CreditRiskPredictor(MODELS_DIR)
    explainers = {}
    for m_name, fname in MODEL_REGISTRY.items():
        pipe = joblib.load(os.path.join(MODELS_DIR, fname))
        explainers[m_name] = CreditRiskExplainer(pipe, X_train, m_name)
    return predictor, explainers


@st.cache_data
def load_dashboard_data():
    raw_df = pd.read_csv(RAW_CSV_PATH, keep_default_na=False)
    with open(EVAL_JSON_PATH, "r") as f:
        eval_metrics = json.load(f)
    return raw_df, eval_metrics


@st.cache_data
def load_split_sizes() -> dict:
    return {
        "train": len(pd.read_csv(TRAIN_CSV_PATH, keep_default_na=False)),
        "test": len(pd.read_csv(TEST_CSV_PATH, keep_default_na=False)),
    }


@st.cache_data
def load_form_defaults() -> dict:
    """Starting values for the form: training median (numbers) and most common option (categories)."""
    X_train = pd.read_csv(TRAIN_CSV_PATH, keep_default_na=False)
    predictor, _ = load_resources()
    defaults = {}
    for col, meta in predictor.schema["numerical_features"].items():
        defaults[col] = int(meta["median"])
    for col in predictor.schema["categorical_features"]:
        defaults[col] = str(X_train[col].mode().iloc[0])
    return defaults


def get_db() -> PredictionDatabase:
    # CREDISCORE_DB_PATH lets automated tests use a temporary database.
    return PredictionDatabase(os.environ.get("CREDISCORE_DB_PATH", DB_PATH))
