"""
CrediScore AI — Phase 6: Explainable AI (Global Feature Importance & Local SHAP)
Provides model-level feature importance and applicant-level SHAP explanations
for Logistic Regression, Random Forest, and Decision Tree pipelines.
"""

import numpy as np
import pandas as pd
import shap

EXPLAINABILITY_LIMITATION = (
    "Note: Feature importance and SHAP values describe how this prototype model "
    "weighted the input features mathematically. They reflect statistical patterns "
    "in historical data—not real-world causation—and do not guarantee fairness."
)


class CreditRiskExplainer:
    """Computes global importance and local SHAP explanations for fitted Pipelines."""

    def __init__(self, pipeline, X_train_raw: pd.DataFrame, model_name: str):
        self.pipeline = pipeline
        self.model_name = model_name
        self.preprocessor = pipeline.named_steps["preprocessor"]
        self.classifier = pipeline.named_steps["classifier"]

        self.feature_names = self.preprocessor.get_feature_names_out().tolist()
        self.X_bg = self.preprocessor.transform(X_train_raw)

        # Initialize the appropriate exact SHAP explainer
        if hasattr(self.classifier, "coef_"):
            self.explainer = shap.LinearExplainer(self.classifier, self.X_bg)
            self.explainer_type = "LinearExplainer"
        else:
            self.explainer = shap.TreeExplainer(self.classifier)
            self.explainer_type = "TreeExplainer"

    def get_global_importance(self, top_n: int = 12) -> pd.DataFrame:
        """Returns top_n most influential encoded features globally."""
        if hasattr(self.classifier, "coef_"):
            coefs = self.classifier.coef_[0]
            df_imp = pd.DataFrame({
                "feature": self.feature_names,
                "importance": np.abs(coefs),
                "signed_weight": coefs,
            })
        else:
            importances = self.classifier.feature_importances_
            df_imp = pd.DataFrame({
                "feature": self.feature_names,
                "importance": importances,
                "signed_weight": importances,
            })

        return (
            df_imp.sort_values("importance", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )

    def explain_applicant(self, applicant_df: pd.DataFrame, top_n: int = 8) -> dict:
        """
        Computes local SHAP values for a single-row DataFrame and returns
        the top_n features pushing risk UP (positive) or DOWN (negative).
        """
        X_row = self.preprocessor.transform(applicant_df)
        raw_shap = self.explainer.shap_values(X_row)

        # Normalize SHAP output across SHAP versions & binary tree/linear explainers
        if isinstance(raw_shap, list):
            # Older TreeExplainer format: [class_0_array, class_1_array]
            vals = np.asarray(raw_shap[1])[0]
        else:
            arr = np.asarray(raw_shap)
            if arr.ndim == 3:
                # Newer TreeExplainer format: (n_samples, n_features, 2)
                vals = arr[0, :, 1]
            elif arr.ndim == 2:
                vals = arr[0]
            else:
                vals = arr

        # Extract base value safely for class 1
        base_val = self.explainer.expected_value
        if isinstance(base_val, (list, np.ndarray)):
            base_val = float(np.asarray(base_val).ravel()[-1])
        else:
            base_val = float(base_val)

        contrib_df = pd.DataFrame({
            "feature": self.feature_names,
            "shap_value": vals,
            "abs_shap": np.abs(vals),
            "direction": np.where(vals >= 0, "Increases Risk", "Decreases Risk"),
        }).sort_values("abs_shap", ascending=False)

        top_factors = contrib_df.head(top_n).reset_index(drop=True)

        return {
            "model_name": self.model_name,
            "explainer_type": self.explainer_type,
            "base_value": round(base_val, 4),
            "top_factors": top_factors.to_dict(orient="records"),
            "limitation_note": EXPLAINABILITY_LIMITATION,
        }
