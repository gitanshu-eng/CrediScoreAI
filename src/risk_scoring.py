"""
CrediScore AI — Phase 5: Risk Scoring & Categorization Logic
Converts model Bad-Risk probability into an interpretable 0–100 prototype risk score
and documented Low / Medium / High risk categories.
"""

LOW_RISK_MAX = 35.0      # [0.0, 35.0)  -> Low Risk
MEDIUM_RISK_MAX = 65.0   # [35.0, 65.0) -> Medium Risk
                         # [65.0, 100.0] -> High Risk

SCORE_DISCLAIMER = (
    "Prototype Risk Score (0–100, higher = higher estimated risk). "
    "Derived from uncalibrated model probabilities for educational purposes only; "
    "not an official credit score or automated lending decision."
)


def calculate_risk_score(bad_risk_probability: float) -> float:
    """Maps probability in [0.0, 1.0] to a 0.0–100.0 risk score (higher = riskier)."""
    prob = max(0.0, min(1.0, float(bad_risk_probability)))
    return round(prob * 100.0, 1)


def classify_risk_category(risk_score: float) -> dict:
    """
    Assigns Low / Medium / High Risk using documented, transparent thresholds:
      - Low Risk    : score < 35.0
      - Medium Risk : 35.0 <= score < 65.0
      - High Risk   : score >= 65.0
    """
    if risk_score < LOW_RISK_MAX:
        return {
            "category": "Low Risk",
            "color": "#2ecc71",
            "threshold_rule": f"Risk Score < {LOW_RISK_MAX}",
            "interpretation": "Applicant profile aligns strongly with historical Good Risk records.",
        }
    elif risk_score < MEDIUM_RISK_MAX:
        return {
            "category": "Medium Risk",
            "color": "#f39c12",
            "threshold_rule": f"{LOW_RISK_MAX} <= Risk Score < {MEDIUM_RISK_MAX}",
            "interpretation": "Borderline risk profile near the decision boundary; closer review recommended.",
        }
    else:
        return {
            "category": "High Risk",
            "color": "#e74c3c",
            "threshold_rule": f"Risk Score >= {MEDIUM_RISK_MAX}",
            "interpretation": "Applicant profile shows elevated risk indicators compared to historical data.",
        }
