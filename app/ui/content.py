"""
CrediScore AI — Plain-language content layer for the beginner-friendly UI.

Holds field labels, help text, wizard step groupings, friendly option labels and
the translation of encoded (one-hot) SHAP feature names into readable text.

Everything here is presentation only: option *values* are always the exact
strings from feature_schema.json, so the prediction pipeline receives the same
inputs it was trained on. Friendly labels are applied through `format_func`.
"""

from __future__ import annotations

from src.localization import format_inr
from src.risk_scoring import NEAR_PRIME_MIN, score_for_probability

# scikit-learn's `predict()` for these binary classifiers picks the class with the
# highest predicted probability, i.e. "Bad Credit Risk" when P(bad) > P(good), which
# means P(bad) above 0.5. An exact tie (P(bad) == 0.5, possible in Decision Tree
# leaves) goes to "Good Credit Risk". This is the existing model behaviour; it is
# documented here only so the UI can explain it. tests/test_ui_layer.py verifies it
# against every saved model.
DECISION_THRESHOLD = 0.5
# The same threshold on the 300–900 scale: 900 - 0.5 × 600 = 600.
DECISION_SCORE = score_for_probability(DECISION_THRESHOLD)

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
            "residency_status",
        ],
    },
]

# Features that describe who a person is rather than their finances. They come from
# the historical benchmark dataset and are kept so the model receives every input it
# was trained on.
SENSITIVE_FEATURES = {"age_years", "personal_status", "residency_status"}

SENSITIVE_NOTE = (
    "Age, personal status and residency status come from the historical benchmark dataset "
    "the model was trained on. They are kept here only so the educational model receives "
    "all 20 of its original inputs. Under Indian lending norms, features like these would "
    "need careful review for fairness and legal compliance before any real use."
)

CURRENCY_NOTE = (
    "Amounts are in Indian Rupees (₹). The training records come from a historical benchmark "
    "and were converted at a fixed rate of 1 DM = ₹50."
)

# ---------------------------------------------------------------------------
# Field metadata: label, short label (used in explanations), help text, widget
# ---------------------------------------------------------------------------
FIELDS: dict[str, dict] = {
    # --- Step 1: Loan details ---
    "credit_amount": {
        "label": "Loan Amount (₹ INR)",
        "short": "Loan amount",
        "help": "Enter the amount of money the applicant wants to borrow, in rupees.",
        "widget": "number",
        "unit": "₹",
    },
    "duration_months": {
        "label": "Loan tenure (months)",
        "short": "Loan tenure",
        "help": "How long will the applicant take to repay the loan?",
        "widget": "slider",
        "unit": "months",
    },
    "installment_rate_pct": {
        "label": "EMI-to-Income Burden / FOIR Tier (1–4)",
        "short": "EMI-to-income burden (FOIR tier)",
        "help": (
            "How large the monthly EMI is compared with the applicant's disposable income, similar "
            "to the FOIR (Fixed Obligations to Income Ratio) Indian lenders use. Recorded as a tier "
            "from 1 to 4, where a higher tier means a larger share of income goes to EMIs."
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
        "label": "Repayment track record",
        "short": "Credit history",
        "help": "How has the applicant handled previous loans, EMIs or credit card repayments?",
        "widget": "select",
        "options": {
            "No credits taken / all paid duly": "No previous loans, or all repaid on time",
            "All credits at this bank paid duly": "All loans at this bank repaid on time",
            "Existing credits paid duly till now": "Current loans repaid on time so far",
            "Delay in paying off in the past": "Has delayed EMIs in the past",
            "Critical account / other credits existing": "Critical account, or loans at other banks",
        },
    },
    "checking_status": {
        "label": "Salary / bank account balance",
        "short": "Bank account balance",
        "help": (
            "The applicant's main savings or salary bank account. "
            "What balance do they usually keep in it?"
        ),
        "widget": "select",
        "options": {
            "< ₹0 (Overdraft)": "Overdrawn (below ₹0)",
            "₹0 to < ₹10,000": "₹0 to ₹10,000",
            "≥ ₹10,000 / Salary Account": "₹10,000 or more, or a salary account",
            "No Bank Account": "No bank account",
        },
    },
    "savings_status": {
        "label": "Savings / FD balance",
        "short": "Savings / FD",
        "help": "How much does the applicant hold in savings accounts or fixed deposits (FDs)?",
        "widget": "select",
        "options": {
            "< ₹5,000": "Less than ₹5,000",
            "₹5,000 to < ₹25,000": "₹5,000 to ₹25,000",
            "₹25,000 to < ₹50,000": "₹25,000 to ₹50,000",
            "≥ ₹50,000 (FD/Savings)": "₹50,000 or more (FD / savings)",
            "Unknown / No Savings": "Unknown, or no savings",
        },
    },
    "existing_credits": {
        "label": "Existing loans at this bank",
        "short": "Existing loans at this bank",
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
        "label": "Other EMIs / installment loans",
        "short": "Other EMIs",
        "help": (
            "Is the applicant already paying EMIs elsewhere? An NBFC is a Non-Banking Financial "
            "Company; BNPL means Buy Now, Pay Later."
        ),
        "widget": "select",
        "options": {
            "None": "None",
            "Bank / NBFC Loan": "Yes, a bank or NBFC loan",
            "BNPL / Retail EMI": "Yes, BNPL or a retail EMI",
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
        "help": "Does the applicant own their house, rent, or live with parents or in company quarters?",
        "widget": "select",
        "options": {
            "Owned House": "Owns their house",
            "Rented": "Rented",
            "Parental / Company Quarters": "Parental home or company quarters",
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
        "label": "Most valuable asset",
        "short": "Most valuable asset",
        "help": "The most valuable asset the applicant owns.",
        "widget": "select",
        "options": {
            "Real Estate": "Real estate (house / land)",
            "LIC / PPF / Mutual Funds": "LIC policy, PPF or mutual funds",
            "Car / Two-Wheeler / Other": "Car, two-wheeler or other",
            "No Known Property": "No known property",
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
        "help": "Sex and marital status as recorded in the historical benchmark dataset.",
        "widget": "select",
    },
    "own_telephone": {
        "label": "Registered phone",
        "short": "Registered phone",
        "help": "Does the applicant have a phone number registered in their name?",
        "widget": "select",
        "options": {
            "None": "No",
            "Yes, Registered Phone": "Yes, registered in their name",
        },
    },
    "residency_status": {
        "label": "Residency status (dataset category)",
        "short": "Residency status",
        "help": (
            "Resident Indian or NRI (Non-Resident Indian). In this adapted dataset it replaces "
            "the original benchmark's foreign-worker field."
        ),
        "widget": "select",
        "options": {
            "Resident Indian": "Resident Indian",
            "NRI / Non-Resident": "NRI / Non-Resident",
        },
    },
}

ALL_FIELDS = [f for step in STEPS for f in step["fields"]]

# Exact phrasings for a few one-hot factors, matching the product copy.
FACTOR_TITLE_OVERRIDES = {
    "checking_status_No Bank Account": "No Bank Account",
    "other_installment_plans_Bank / NBFC Loan": "Existing Bank / NBFC Loan EMI",
    "other_installment_plans_BNPL / Retail EMI": "Existing BNPL / Retail EMI",
    "housing_Parental / Company Quarters": "Housing: Parental Home / Company Quarters",
    "housing_Owned House": "Housing: Owns Their House",
    "housing_Rented": "Housing: Rented",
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
    "The records are adapted from the UCI Statlog German Credit benchmark (1994): amounts were "
    "converted at 1 DM = ₹50 and labels renamed to Indian banking terms. No Indian applicant data was used.",
    "Some relabelled fields are approximations. For example, residency status replaces the original "
    "foreign-worker field, so its patterns do not describe real NRI borrowers.",
    "Historical patterns may not reflect modern lending conditions.",
    "Demographic and personal features may reflect historical biases.",
    "The 300–900 score is a CIBIL-style rescaling of an uncalibrated model estimate. It is not "
    "an official CIBIL or RBI credit bureau score, or a real-world default probability.",
    "Model predictions do not establish causation or guarantee fairness.",
]

DISCLAIMER = (
    "This application is an educational machine learning prototype adapted from the UCI "
    "Statlog German Credit benchmark into INR (1 DM ≈ ₹50) and Indian banking terms. It is not "
    "an official CIBIL or RBI credit bureau score, a calibrated default probability, or an "
    "automated loan approval system."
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
    """Readable value for summaries, e.g. '₹1,25,000' or 'Owns their house'."""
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
        return format_inr(num)
    return f"{text} {unit}".strip()


def _lower_first(text: str) -> str:
    """'Other EMI' -> 'other EMI' (keeps acronyms such as EMI, FD, NRI intact)."""
    if len(text) > 1 and text[1].isupper():
        return text
    return text[:1].lower() + text[1:]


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
            detail = f"The applicant's {_lower_first(short)} is \u201c{cat_text}\u201d."
        else:
            title = f"{short}: not \u201c{cat_text}\u201d"
            detail = (
                f"The applicant's {_lower_first(short)} is \u201c{format_value(feature, actual)}\u201d, "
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
    output (credit_score, risk_category, predicted_class, bad_risk_probability).
    """
    score = pred["credit_score"]
    category = pred["risk_category"]
    prob_pct = pred["bad_risk_probability"] * 100
    threshold_pct = DECISION_THRESHOLD * 100
    decision_score = f"{DECISION_SCORE:.0f}"

    first = (
        f"The {pred['model_used']} model gives this applicant a CIBIL-style credit score of "
        f"{score} out of 900, which falls in the {category} band."
    )
    if pred["predicted_class"] == 1:
        second = (
            f"Its predicted class is Bad Credit Risk because the model's bad-risk estimate "
            f"({prob_pct:.1f}%) is above its {threshold_pct:.0f}% classification threshold, "
            f"which corresponds to a score below {decision_score}."
        )
    elif abs(pred["bad_risk_probability"] - DECISION_THRESHOLD) < 1e-9:
        second = (
            f"Its predicted class is Good Credit Risk: the model's bad-risk estimate is exactly at "
            f"its {threshold_pct:.0f}% classification threshold (a score of {decision_score}), a tie "
            f"between the two classes, and ties are classified as Good Credit Risk."
        )
    else:
        second = (
            f"Its predicted class is Good Credit Risk because the model's bad-risk estimate "
            f"({prob_pct:.1f}%) is below its {threshold_pct:.0f}% classification threshold, "
            f"which corresponds to a score above {decision_score}."
        )
    third = ""
    if pred["predicted_class"] == 0 and score < NEAR_PRIME_MIN:
        third = (
            f" The risk band and the predicted class follow separate rules: the Sub-Prime band "
            f"covers scores below {NEAR_PRIME_MIN}, while the model only predicts Bad Credit Risk "
            f"below about {decision_score}. A score between {decision_score} and {NEAR_PRIME_MIN - 1} "
            f"is therefore High Risk (Sub-Prime) but still classified as Good Credit Risk."
        )
    return f"{first} {second}{third}"
