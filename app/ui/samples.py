"""
CrediScore AI — Fictional sample applicants for the "Try Sample Applicant" feature.

Each profile fills all 20 original features with valid schema values. No expected
score or class is stored here: results always come from the live ML pipeline.
"""

SAMPLE_APPLICANTS = {
    "established": {
        "name": "Sample A — Established Professional",
        "description": (
            "A mid-career salaried professional borrowing ₹1.25 lakh for a used car, with an FD, "
            "a long employment record and a house they own."
        ),
        "inputs": {
            "credit_amount": 125000,
            "duration_months": 12,
            "installment_rate_pct": 2,
            "purpose": "Car (used)",
            "credit_history": "All credits at this bank paid duly",
            "checking_status": "≥ ₹10,000 / Salary Account",
            "savings_status": "≥ ₹50,000 (FD/Savings)",
            "existing_credits": 1,
            "other_debtors": "None",
            "other_installment_plans": "None",
            "employment_since": ">= 7 years",
            "job": "Skilled employee / official",
            "age_years": 45,
            "housing": "Owned House",
            "residence_since": 4,
            "property_magnitude": "Real Estate",
            "num_dependents": 1,
            "personal_status": "Male: married/widowed",
            "own_telephone": "Yes, Registered Phone",
            "residency_status": "NRI / Non-Resident",
        },
    },
    "first_time": {
        "name": "Sample B — Young First-Time Borrower",
        "description": (
            "A young applicant in a new job asking for a ₹4 lakh, three-year business loan, "
            "with an overdrawn account and little savings."
        ),
        "inputs": {
            "credit_amount": 400000,
            "duration_months": 36,
            "installment_rate_pct": 4,
            "purpose": "Business",
            "credit_history": "Existing credits paid duly till now",
            "checking_status": "< ₹0 (Overdraft)",
            "savings_status": "< ₹5,000",
            "existing_credits": 1,
            "other_debtors": "None",
            "other_installment_plans": "None",
            "employment_since": "< 1 year",
            "job": "Skilled employee / official",
            "age_years": 23,
            "housing": "Rented",
            "residence_since": 1,
            "property_magnitude": "No Known Property",
            "num_dependents": 1,
            "personal_status": "Female: divorced/separated/married",
            "own_telephone": "None",
            "residency_status": "NRI / Non-Resident",
        },
    },
    "renovation": {
        "name": "Sample C — Home Repair Loan",
        "description": (
            "A renter with a few years in their job borrowing ₹2.1 lakh for repairs, with a low "
            "bank balance, some savings and an existing bank EMI."
        ),
        "inputs": {
            "credit_amount": 210000,
            "duration_months": 24,
            "installment_rate_pct": 3,
            "purpose": "Repairs",
            "credit_history": "Existing credits paid duly till now",
            "checking_status": "₹0 to < ₹10,000",
            "savings_status": "₹5,000 to < ₹25,000",
            "existing_credits": 2,
            "other_debtors": "None",
            "other_installment_plans": "Bank / NBFC Loan",
            "employment_since": "1 to < 4 years",
            "job": "Skilled employee / official",
            "age_years": 34,
            "housing": "Rented",
            "residence_since": 2,
            "property_magnitude": "Car / Two-Wheeler / Other",
            "num_dependents": 2,
            "personal_status": "Male: single",
            "own_telephone": "Yes, Registered Phone",
            "residency_status": "NRI / Non-Resident",
        },
    },
}

SAMPLE_NOTE = (
    "This is a fictional educational example, not a real person. "
    "You can change any detail before running the analysis."
)
