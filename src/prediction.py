"""
CrediScore AI — Phase 5: Unified Prediction Engine & Input Validation
Loads trained Scikit-learn Pipelines, validates applicant inputs against feature_schema.json,
and returns structured risk predictions.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd

from src.risk_scoring import (
    calculate_credit_score,
    classify_risk_category,
    SCORE_DISCLAIMER,
)

MODEL_REGISTRY = {
    "Logistic Regression": "logistic_regression.joblib",
    "Random Forest": "random_forest.joblib",
    "Decision Tree": "decision_tree.joblib",
}

DEFAULT_MODEL = "Logistic Regression"


class CreditRiskPredictor:
    """Loads saved pipelines and schema from models/saved_models/ for inference."""

    def __init__(self, models_dir: str):
        self.models_dir = models_dir
        self.schema_path = os.path.join(models_dir, "feature_schema.json")
        if not os.path.exists(self.schema_path):
            raise FileNotFoundError(f"Feature schema not found at: {self.schema_path}")

        with open(self.schema_path, "r") as f:
            self.schema = json.load(f)

        self.num_cols = list(self.schema["numerical_features"].keys())
        self.cat_cols = list(self.schema["categorical_features"].keys())
        self.all_cols = self.num_cols + self.cat_cols
        self._loaded_models = {}

    def load_model(self, model_name: str = DEFAULT_MODEL):
        if model_name not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown model '{model_name}'. Available: {list(MODEL_REGISTRY.keys())}"
            )
        if model_name not in self._loaded_models:
            path = os.path.join(self.models_dir, MODEL_REGISTRY[model_name])
            if not os.path.exists(path):
                raise FileNotFoundError(f"Trained model not found at: {path}")
            self._loaded_models[model_name] = joblib.load(path)
        return self._loaded_models[model_name]

    def validate_and_prepare_input(self, applicant_data: dict) -> tuple[pd.DataFrame, list[str]]:
        """
        Validates applicant inputs against training schema.
        - Converts missing/None fields to np.nan so the Pipeline's SimpleImputer handles them safely.
        - Logs non-fatal warnings for out-of-range numeric values or unseen categories.
        - Raises ValueError if a numerical field cannot be parsed as a number.
        """
        if not isinstance(applicant_data, dict):
            raise ValueError("Applicant input must be a dictionary.")

        warnings_list = []
        cleaned = {}

        for col in self.num_cols:
            val = applicant_data.get(col, None)
            if val is None or (isinstance(val, str) and val.strip() == ""):
                cleaned[col] = np.nan
                warnings_list.append(f"Missing numerical field '{col}' (will use training median).")
            else:
                try:
                    num_val = float(val)
                except (TypeError, ValueError):
                    raise ValueError(f"Invalid numerical value for '{col}': {val!r}")
                bounds = self.schema["numerical_features"][col]
                if num_val < bounds["min"] or num_val > bounds["max"]:
                    warnings_list.append(
                        f"'{col}' ({num_val}) is outside training range [{bounds['min']}, {bounds['max']}]."
                    )
                cleaned[col] = num_val

        for col in self.cat_cols:
            val = applicant_data.get(col, None)
            if val is None or (isinstance(val, str) and val.strip() == ""):
                cleaned[col] = np.nan
                warnings_list.append(f"Missing categorical field '{col}' (will use training mode).")
            else:
                str_val = str(val).strip()
                valid_opts = self.schema["categorical_features"][col]
                if str_val not in valid_opts:
                    warnings_list.append(
                        f"Unseen category '{str_val}' for '{col}' (handled safely by OneHotEncoder)."
                    )
                cleaned[col] = str_val

        return pd.DataFrame([cleaned], columns=self.all_cols), warnings_list

    def predict(self, applicant_data: dict, model_name: str = DEFAULT_MODEL) -> dict:
        """Runs end-to-end validation, probability prediction, 300–900 credit scoring, and risk banding."""
        input_df, warnings_list = self.validate_and_prepare_input(applicant_data)
        pipe = self.load_model(model_name)

        pred_class = int(pipe.predict(input_df)[0])
        if hasattr(pipe, "predict_proba"):
            bad_risk_prob = float(pipe.predict_proba(input_df)[0][1])
        else:
            bad_risk_prob = float(pred_class)

        credit_score = calculate_credit_score(bad_risk_prob)
        cat_info = classify_risk_category(credit_score)

        return {
            "model_used": model_name,
            "predicted_class": pred_class,
            "predicted_label": "Bad Credit Risk" if pred_class == 1 else "Good Credit Risk",
            "bad_risk_probability": round(bad_risk_prob, 4),
            "credit_score": credit_score,
            "risk_category": cat_info["category"],
            "risk_tier": cat_info["tier"],
            "risk_color": cat_info["color"],
            "threshold_rule": cat_info["threshold_rule"],
            "interpretation": cat_info["interpretation"],
            "validation_warnings": warnings_list,
            "disclaimer": SCORE_DISCLAIMER,
        }
