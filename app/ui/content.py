"""
CrediScore AI — Plain-language content layer for the beginner-friendly UI.

Holds field labels, help text, wizard step groupings, friendly option labels and
the translation of encoded (one-hot) SHAP feature names into readable text.

Everything here is presentation only: option *values* are always the exact
strings from feature_schema.json, so the prediction pipeline receives the same
inputs it was trained on. Friendly labels are applied through `format_func`.
"""

from __future__ import annotations

# scikit-learn's `predict()` for these binary classifiers picks the class with the
# highest predicted probability, i.e. "Bad Credit Risk" when P(bad) > P(good), which
# means P(bad) above 0.5. An exact tie (P(bad) == 0.5, possible in Decision Tree
# leaves) goes to "Good Credit Risk". This is the existing model behaviour; it is
# documented here only so the UI can explain it. tests/test_ui_layer.py verifies it
# against every saved model.
DECISION_THRESHOLD = 0.5

# ---------------------------------------------------------------------------
# Wizard steps
# ---------------------------------------------------------------------------
STEPS = [
    {
        "key": "loan",
        "title": "Loan Details",
        "intro": "Start with the loan itself: how much money, for how long, and what it is for.",
        "fields": ["credit_amount", "duration_months", "installment_rate_pct", "purpose"],
    },
    {
        "key": "financial",
        "title": "Financial Background",
        "intro": "Next, the applicant's banking situation and how they have handled credit before.",
        "fields": [
            "credit_history",
            "checking_status",
            "savings_status",
            "existing_credits",
            "other_debtors",
            "other_installment_plans",
        ],
    },
    {
        "key": "profile",
        "title": "Applicant Profile",
        "intro": "Finally, a few details about the applicant's work, home and personal situation.",
        "fields": [
            "employment_since",
            "job",
            "age_years",
            "housing",
            "residence_since",
            "property_magnitude",
            "num_dependents",
            "personal_status",
            "own_telephone",
            "foreign_worker",
        ],
    },
]

# Features that describe who a person is rather than their finances. They exist in
# the 1994 dataset and are kept so the model receives every input it was trained on.
SENSITIVE_FEATURES = {"age_years", "personal_status", "foreign_worker"}

SENSITIVE_NOTE = (
    "Age, personal status and foreign-worker status are part of the historical 1994 "
    "dataset the model was trained on. They are kept here only so the educational model "
    "receives all 20 of its original inputs. A responsible real-world lending system "
    "would need to review features like these for fairness and legal compliance."
)

CURRENCY_NOTE = (
    "Amounts are in DM (Deutsche Mark), the German currency used when the dataset "
    "was collected."
)

# ---------------------------------------------------------------------------
# Field metadata: label, short label (used in explanations), help text, widget
# ---------------------------------------------------------------------------
FIELDS: dict[str, dict] = {
    # --- Step 1: Loan details ---
    "credit_amount": {
        "label": "Credit amount (DM)",
        "short": "Credit amount",
        "help": "Enter the amount of money the applicant wants to borrow.",
        "widget": "number",
        "unit": "DM",
    },
    "duration_months": {
        "label": "Loan duration (months)",
        "short": "Loan duration",
        "help": "How long will the applicant take to repay the loan?",
        "widget": "slider",
        "unit": "months",
    },
    "installment_rate_pct": {
        "label": "Installment rate (1–4)",
        "short": "Installment rate",
        "help": (
            "How large each repayment is compared with the applicant's disposable income. "
            "The original dataset records it as a code from 1 to 4, where a higher code "
            "means a larger share of income."
        ),
        "widget": "select_slider",
        "unit": "",
    },
    "purpose": {
        "label": "Loan purpose",
        "short": "Loan purpose",
        "help": "What will the applicant use the money for?",
        "widget": "select",
    },
    # --- Step 2: Financial background ---
    "credit_history": {
        "label": "Credit history",
        "short": "Credit history",
        "help": "How has the applicant handled previous credit or loan repayments?",
        "widget": "select",
        "options": {
            "No credits taken / all paid duly": "No previous credit, or all credit repaid on time",
            "All credits at this bank paid duly": "All credit at this bank repaid on time",
            "Existing credits paid duly till now": "Current credit repaid on time so far",
            "Delay in paying off in the past": "Has delayed repayments in the past",
            "Critical account / other credits existing": "Critical account, or credit at other banks",
        },
    },
    "checking_status": {
        "label": "Checking account balance",
        "short": "Checking account",
        "help": (
            "A checking (current) account is an everyday bank account. "
            "What balance does the applicant usually keep in it?"
        ),
        "widget": "select",
        "options": {
            "< 0 DM": "Overdrawn (below 0 DM)",
            "0 to < 200 DM": "Low balance (0 to 200 DM)",
            ">= 200 DM / salary assignment": "200 DM or more, or salary paid into it",
            "No checking account": "No checking account",
        },
    },
    "savings_status": {
        "label": "Savings",
        "short": "Savings",
        "help": "How much money does the applicant have in savings accounts or bonds?",
        "widget": "select",
        "options": {
            "< 100 DM": "Less than 100 DM",
            "100 to < 500 DM": "100 to 500 DM",
            "500 to < 1000 DM": "500 to 1,000 DM",
            ">= 1000 DM": "1,000 DM or more",
            "Unknown / no savings account": "Unknown, or no savings account",
        },
    },
    "existing_credits": {
        "label": "Existing credits at this bank",
        "short": "Existing credits at this bank",
        "help": "How many loans or credit lines does the applicant already have with this bank?",
        "widget": "slider",
        "unit": "",
    },
    "other_debtors": {
        "label": "Co-applicant or guarantor",
        "short": "Co-applicant / guarantor",
        "help": (
            "A co-applicant shares the loan. A guarantor promises to repay "
            "if the applicant cannot."
        ),
        "widget": "select",
        "options": {
            "None": "No one else",
            "Co-applicant": "A co-applicant shares the loan",
            "Guarantor": "A guarantor backs the loan",
        },
    },
    "other_installment_plans": {
        "label": "Other installment plans",
        "short": "Other installment plan",
        "help": "Is the applicant already paying off something in installments elsewhere?",
        "widget": "select",
        "options": {
            "None": "None",
            "Bank": "Yes, with a bank",
            "Stores": "Yes, with a store",
        },
    },
    # --- Step 3: Applicant profile ---
    "employment_since": {
        "label": "Time in current job",
        "short": "Employment duration",
        "help": "How long has the applicant worked for their current employer?",
        "widget": "select",
        "options": {
            "Unemployed": "Unemployed",
            "< 1 year": "Less than 1 year",
            "1 to < 4 years": "1 to 4 years",
            "4 to < 7 years": "4 to 7 years",
            ">= 7 years": "7 years or more",
        },
    },
    "job": {
        "label": "Job type",
        "short": "Job type",
        "help": "The applicant's type of work and skill level, as categorised in the dataset.",
        "widget": "select",
    },
    "age_years": {
        "label": "Age (years)",
        "short": "Age",
        "help": "The applicant's age.",
        "widget": "slider",
        "unit": "years",
    },
    "housing": {
        "label": "Housing",
        "short": "Housing status",
        "help": "Does the applicant own their home, rent it, or live there without paying rent?",
        "widget": "select",
        "options": {
            "Own": "Owns their home",
            "Rent": "Rents",
            "For free": "Lives rent-free",
        },
    },
    "residence_since": {
        "label": "Time at current address (1–4)",
        "short": "Time at current address",
        "help": (
            "How long the applicant has lived at their current address. The dataset records "
            "it as a code from 1 to 4, where a higher code means longer."
        ),
        "widget": "select_slider",
        "unit": "",
    },
    "property_magnitude": {
        "label": "Most valuable property",
        "short": "Property",
        "help": "The most valuable asset the applicant owns.",
        "widget": "select",
        "options": {
            "Real estate": "Real estate",
            "Building society savings / life insurance": "Building-society savings or life insurance",
            "Car or other": "Car or other",
            "Unknown / no property": "No known property",
        },
    },
    "num_dependents": {
        "label": "People financially supported",
        "short": "Dependents",
        "help": "How many people does the applicant financially support? (The dataset uses 1 or 2.)",
        "widget": "radio",
        "unit": "",
    },
    "personal_status": {
        "label": "Personal status (dataset category)",
        "short": "Personal status",
        "help": "Sex and marital status as recorded in the 1994 dataset.",
        "widget": "select",
    },
    "own_telephone": {
        "label": "Registered telephone",
        "short": "Registered telephone",
        "help": "Does the applicant have a telephone registered in their name?",
        "widget": "select",
        "options": {
            "None": "No",
            "Yes, registered": "Yes, registered in their name",
        },
    },
    "foreign_worker": {
        "label": "Foreign worker (dataset category)",
        "short": "Foreign worker",
        "help": "Whether the applicant was recorded as a foreign worker in the 1994 dataset.",
        "widget": "select",
    },
}

ALL_FIELDS = [f for step in STEPS for f in step["fields"]]

# Exact phrasings for a few one-hot factors, matching the product copy.
FACTOR_TITLE_OVERRIDES = {
    "checking_status_No checking account": "No Checking Account",
    "other_installment_plans_Bank": "Other Installment Plan with a Bank",
    "other_installment_plans_Stores": "Other Installment Plan with a Store",
    "housing_For free": "Housing Status: Living Rent-Free",
    "housing_Own": "Housing Status: Owns Their Home",
    "housing_Rent": "Housing Status: Renting",
}

# ---------------------------------------------------------------------------
# Model and metric explanations
# ---------------------------------------------------------------------------
MODEL_INFO = {
    "Logistic Regression": {
        "summary": "A machine learning model that estimates risk using weighted relationships between applicant features.",
        "analogy": (
            "Each input gets a weight learned from past applicants. The weighted inputs are "
            "added together and converted into a risk estimate."
        ),
        "strength": "Easy to interpret, and the best overall score on unseen test data in this project.",
    },
    "Random Forest": {
        "summary": "A model that combines the predictions of multiple decision trees to produce a result.",
        "analogy": (
            "200 different decision trees each give an opinion, and the forest averages them. "
            "This makes it steadier than any single tree."
        ),
        "strength": "Captures interactions between inputs; close to Logistic Regression in test performance.",
    },
    "Decision Tree": {
        "summary": "A model that follows a sequence of decision rules to classify an applicant.",
        "analogy": (
            "Like a flowchart of yes/no questions about the inputs, for example whether the loan "
            "duration is above a certain number of months, that ends in a risk estimate."
        ),
        "strength": "The easiest to follow step by step, but the least accurate of the three here.",
    },
}

METRIC_INFO = {
    "Accuracy": "How often the model predicted correctly.",
    "Precision": "How often its bad-risk predictions were actually bad-risk cases.",
    "Recall": "How many actual bad-risk cases it identified.",
    "F1-Score": "A balance between precision and recall.",
    "ROC-AUC": "How well the model separates the two classes across classification thresholds (0.5 = guessing, 1.0 = perfect).",
}

LIMITATIONS = [
    "The dataset contains only 1,000 historical records.",
    "The data comes from the UCI Statlog German Credit Dataset, collected in Germany in 1994.",
    "Historical patterns may not reflect modern lending conditions.",
    "Demographic and personal features may reflect historical biases.",
    "The score is not calibrated for real-world loan default probability.",
    "Model predictions do not establish causation or guarantee fairness.",
]

DISCLAIMER = (
    "This application is an educational machine learning prototype trained on the UCI "
    "Statlog German Credit Dataset. It is not an official credit score, calibrated default "
    "probability, or automated loan approval system."
)

SHAP_PRIMER = (
    "These factors come from SHAP, an Explainable AI method. SHAP measures how much each "
    "input pushed this model's risk estimate up or down, compared with an average applicant "
    "in the training data. It describes how the model weighs inputs, not what causes real-world risk."
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def option_label(feature: str, value) -> str:
    """Friendly display text for a schema option value (identity if no mapping)."""
    return FIELDS.get(feature, {}).get("options", {}).get(value, str(value))


def format_value(feature: str, value) -> str:
    """Readable value for summaries, e.g. '2,500 DM' or 'Owns their home'."""
    if value is None or value == "":
        return "Not provided"
    meta = FIELDS.get(feature, {})
    if "options" in meta or meta.get("widget") == "select":
        return option_label(feature, value)
    unit = meta.get("unit", "")
    try:
        num = float(value)
        text = f"{num:,.0f}" if num == int(num) else f"{num:,.1f}"
    except (TypeError, ValueError):
        return str(value)
    if feature == "credit_amount":
        return f"{text} DM"
    return f"{text} {unit}".strip()


def split_encoded_feature(encoded: str, categorical_features: list[str]) -> tuple[str, str | None]:
    """
    Splits an encoded feature name into (original_feature, category).
    Numerical features return (name, None). One-hot names are '<feature>_<category>';
    feature names contain underscores, so the longest matching prefix wins.
    """
    for col in sorted(categorical_features, key=len, reverse=True):
        prefix = col + "_"
        if encoded.startswith(prefix):
            return col, encoded[len(prefix):]
    return encoded, None


def describe_factor(
    factor: dict,
    applicant_inputs: dict,
    categorical_features: list[str],
    numerical_schema: dict,
    max_abs: float,
) -> dict:
    """
    Translates one SHAP factor (from CreditRiskExplainer.explain_applicant) into plain
    language. Only states facts: the applicant's actual value and the direction/size of
    the SHAP contribution. It never adds financial reasons SHAP does not establish.
    """
    encoded = factor["feature"]
    shap_value = float(factor["shap_value"])
    increases = shap_value >= 0
    feature, category = split_encoded_feature(encoded, categorical_features)
    short = FIELDS.get(feature, {}).get("short", feature.replace("_", " ").title())
    actual = applicant_inputs.get(feature)

    if category is None:
        title = short
        median = numerical_schema.get(feature, {}).get("median")
        detail = f"Entered value: {format_value(feature, actual)}."
        if median is not None:
            detail += f" Typical (median) value in the training data: {format_value(feature, median)}."
    else:
        has_it = str(actual) == category
        cat_text = option_label(feature, category)
        if has_it:
            title = FACTOR_TITLE_OVERRIDES.get(encoded, f"{short}: {cat_text}")
            detail = f"The applicant's {short.lower()} is \u201c{cat_text}\u201d."
        else:
            title = f"{short}: not \u201c{cat_text}\u201d"
            detail = (
                f"The applicant's {short.lower()} is \u201c{format_value(feature, actual)}\u201d, "
                f"not \u201c{cat_text}\u201d."
            )

    ratio = abs(shap_value) / max_abs if max_abs > 0 else 0.0
    if ratio >= 0.66:
        strength = "Strong"
    elif ratio >= 0.33:
        strength = "Moderate"
    else:
        strength = "Smaller"

    effect = (
        "This pushed the model's risk estimate up."
        if increases
        else "This pushed the model's risk estimate down."
    )

    return {
        "feature": encoded,
        "original_feature": feature,
        "title": title,
        "detail": detail,
        "effect": effect,
        "increases_risk": increases,
        "strength": strength,
        "relative": ratio,
        "shap_value": shap_value,
    }


def describe_factors(exp: dict, applicant_inputs: dict, schema: dict) -> list[dict]:
    """Plain-language versions of every factor in exp['top_factors'], same order."""
    factors = exp.get("top_factors", [])
    max_abs = max((abs(float(f["shap_value"])) for f in factors), default=0.0)
    cat_cols = list(schema["categorical_features"].keys())
    return [
        describe_factor(f, applicant_inputs, cat_cols, schema["numerical_features"], max_abs)
        for f in factors
    ]


def result_summary(pred: dict) -> str:
    """
    Dynamic plain-language explanation of a prediction, built only from the backend's
    output (risk_score, risk_category, predicted_class, bad_risk_probability).
    """
    score = pred["risk_score"]
    category = pred["risk_category"]
    level = category.replace(" Risk", "").lower()
    prob_pct = pred["bad_risk_probability"] * 100
    threshold_pct = DECISION_THRESHOLD * 100

    first = (
        f"The {pred['model_used']} model assigns this applicant a {level} prototype risk "
        f"score of {score} out of 100."
    )
    if pred["predicted_class"] == 1:
        second = (
            f"Its predicted class is Bad Credit Risk because the model's bad-risk estimate "
            f"({prob_pct:.1f}%) is above its {threshold_pct:.0f}% classification threshold."
        )
    elif abs(pred["bad_risk_probability"] - DECISION_THRESHOLD) < 1e-9:
        second = (
            f"Its predicted class is Good Credit Risk: the model's bad-risk estimate is exactly at "
            f"its {threshold_pct:.0f}% classification threshold, a tie between the two classes, "
            f"and ties are classified as Good Credit Risk."
        )
    else:
        second = (
            f"Its predicted class is Good Credit Risk because the model's bad-risk estimate "
            f"({prob_pct:.1f}%) is below its {threshold_pct:.0f}% classification threshold."
        )
    third = ""
    if category == "Medium Risk":
        third = (
            " The risk category and the predicted class follow separate rules: the Medium band "
            "covers scores from 35 to below 65, so a Medium Risk applicant can be classified "
            "either way depending on which side of the threshold the score falls."
        )
    return f"{first} {second}{third}"
