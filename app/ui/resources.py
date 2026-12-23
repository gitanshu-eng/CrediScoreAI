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
TRAIN_CSV_PATH = os.path.join(PROJECT_ROOT, "dataset/processed/X_train.csv")
TEST_CSV_PATH = os.path.join(PROJECT_ROOT, "dataset/processed/X_test.csv")
EVAL_JSON_PATH = os.path.join(PROJECT_ROOT, "reports/evaluation/test_evaluation_metrics.json")
DB_PATH = os.path.join(PROJECT_ROOT, "database/predictions.db")
VIS_DIR = os.path.join(PROJECT_ROOT, "assets/visualisations")


@st.cache_resource(show_spinner="Loading machine learning models…")
def load_resources():
    X_train = pd.read_csv(TRAIN_CSV_PATH, keep_default_na=False)
    y_train = pd.read_csv(os.path.join(PROJECT_ROOT, 'dataset/processed/y_train.csv'))['risk_target']

    # Verify saved models load with the server's scikit-learn version; if not, re-fit them
    # (~1s) with the project's original hyperparameters and the schema's category order,
    # which reproduces the saved models' behaviour on the localized INR data.
    try:
        for fname in MODEL_REGISTRY.values():
            joblib.load(os.path.join(MODELS_DIR, fname))
    except Exception:
        from src.training import fit_pipelines, save_pipelines, load_category_order

        save_pipelines(fit_pipelines(X_train, y_train, load_category_order(MODELS_DIR)), MODELS_DIR)

    predictor = CreditRiskPredictor(MODELS_DIR)
    explainers = {}
    for m_name, fname in MODEL_REGISTRY.items():
        pipe = joblib.load(os.path.join(MODELS_DIR, fname))
        explainers[m_name] = CreditRiskExplainer(pipe, X_train, m_name)
    return predictor, explainers


@st.cache_data
def load_dashboard_data():
    """Full localized (INR) dataset: the train + test split with its target, 1,000 records."""
    parts = []
    for x_name, y_name in (("X_train.csv", "y_train.csv"), ("X_test.csv", "y_test.csv")):
        X = pd.read_csv(os.path.join(PROJECT_ROOT, "dataset/processed", x_name), keep_default_na=False)
        X["risk_target"] = pd.read_csv(os.path.join(PROJECT_ROOT, "dataset/processed", y_name))["risk_target"]
        parts.append(X)
    raw_df = pd.concat(parts, ignore_index=True)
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
