"""
CrediScore AI — Phase 2: Reusable Preprocessing Pipeline
Builds a leak-free Scikit-learn ColumnTransformer for numerical and categorical features.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERICAL_FEATURES = [
    "duration_months",
    "credit_amount",
    "installment_rate_pct",
    "residence_since",
    "age_years",
    "existing_credits",
    "num_dependents",
]

CATEGORICAL_FEATURES = [
    "checking_status",
    "credit_history",
    "purpose",
    "savings_status",
    "employment_since",
    "personal_status",
    "other_debtors",
    "property_magnitude",
    "other_installment_plans",
    "housing",
    "job",
    "own_telephone",
    "residency_status",
]


def build_preprocessor(scale_numerical: bool = True, categories: dict | None = None) -> ColumnTransformer:
    """
    Creates an unfitted ColumnTransformer:
    - Numerical: Median imputation + optional StandardScaler
    - Categorical: Most-frequent imputation + OneHotEncoder (dense output for SHAP)

    categories (optional): {feature: [ordered labels]} from feature_schema.json. Fixing the
    order keeps one-hot columns in the same positions as the original (alphabetical German)
    labels, so models refit on the localized INR data are identical to the originals.
    """
    encoder_categories = (
        [list(categories[c]) for c in CATEGORICAL_FEATURES] if categories else "auto"
    )
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numerical:
        num_steps.append(("scaler", StandardScaler()))

    numerical_pipeline = Pipeline(steps=num_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(categories=encoder_categories, handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor
