"""
CrediScore AI — CIBIL-style Credit Score (300–900) & Risk Banding

Converts the model's Bad-Risk probability into a 300–900 credit score in the style
used by Indian credit bureaus (higher score = lower estimated risk), and assigns a
Prime / Near-Prime / Sub-Prime risk band.

The score is a linear re-expression of an uncalibrated model probability for
educational purposes. It is not an official CIBIL or RBI credit bureau score.
"""

SCORE_MIN = 300
SCORE_MAX = 900
SCORE_SPAN = SCORE_MAX - SCORE_MIN  # 600

PRIME_MIN = 750        # [750, 900] -> Low Risk (Prime)
NEAR_PRIME_MIN = 650   # [650, 749] -> Medium Risk (Near-Prime)
                       # [300, 649] -> High Risk (Sub-Prime)

SCORE_DISCLAIMER = (
    "Educational ML prototype adapted from the UCI Credit benchmark into INR (1 DM ≈ ₹50) "
    "and Indian banking metrics. Not an official CIBIL or RBI credit bureau score."
)


def calculate_credit_score(bad_risk_probability: float) -> int:
    """Maps P(Bad Risk) in [0, 1] to a 300–900 score: 900 - P × 600 (higher = lower risk)."""
    prob = max(0.0, min(1.0, float(bad_risk_probability)))
    score = int(round(SCORE_MAX - prob * SCORE_SPAN))
    return max(SCORE_MIN, min(SCORE_MAX, score))


def score_for_probability(probability: float) -> float:
    """Unrounded score for a probability, e.g. 0.5 -> 600.0 (used to place thresholds on the scale)."""
    return SCORE_MAX - float(probability) * SCORE_SPAN


def classify_risk_category(credit_score: float) -> dict:
    """
    Assigns a risk band using documented, transparent thresholds:
      - Low Risk (Prime)          : 750 – 900
      - Medium Risk (Near-Prime)  : 650 – 749
      - High Risk (Sub-Prime)     : 300 – 649
    """
    if credit_score >= PRIME_MIN:
        return {
            "category": "Low Risk (Prime)",
            "tier": "Prime",
            "color": "#2ecc71",
            "threshold_rule": f"Credit Score {PRIME_MIN}–{SCORE_MAX}",
            "interpretation": "Applicant profile aligns strongly with historical Good Risk records.",
        }
    elif credit_score >= NEAR_PRIME_MIN:
        return {
            "category": "Medium Risk (Near-Prime)",
            "tier": "Near-Prime",
            "color": "#f39c12",
            "threshold_rule": f"Credit Score {NEAR_PRIME_MIN}–{PRIME_MIN - 1}",
            "interpretation": "Profile shows some risk indicators compared to historical data; closer review recommended.",
        }
    else:
        return {
            "category": "High Risk (Sub-Prime)",
            "tier": "Sub-Prime",
            "color": "#e74c3c",
            "threshold_rule": f"Credit Score {SCORE_MIN}–{NEAR_PRIME_MIN - 1}",
            "interpretation": "Applicant profile shows elevated risk indicators compared to historical data.",
        }
