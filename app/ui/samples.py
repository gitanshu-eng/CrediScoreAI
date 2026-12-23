"""
CrediScore AI — Fictional sample applicants for the "Try Sample Applicant" feature.

Each profile fills all 20 original features with valid schema values. No expected
score or class is stored here: results always come from the live ML pipeline.
"""

SAMPLE_APPLICANTS = {
    "established": {
        "name": "Sample A — Established Professional",
        "description": (
            "A mid-career professional borrowing a modest amount for a used car, with savings, "
            "a long employment record and a home they own."
        ),
        "inputs": {
            "credit_amount": 2500,
            "duration_months": 12,
            "installment_rate_pct": 2,
            "purpose": "Car (used)",
            "credit_history": "All credits at this bank paid duly",
            "checking_status": ">= 200 DM / salary assignment",
            "savings_status": ">= 1000 DM",
            "existing_credits": 1,
            "other_debtors": "None",
            "other_installment_plans": "None",
            "employment_since": ">= 7 years",
            "job": "Skilled employee / official",
            "age_years": 45,
            "housing": "Own",
            "residence_since": 4,
            "property_magnitude": "Real estate",
            "num_dependents": 1,
            "personal_status": "Male: married/widowed",
            "own_telephone": "Yes, registered",
            "foreign_worker": "Yes",
        },
    },
    "first_time": {
        "name": "Sample B — Young First-Time Borrower",
        "description": (
            "A young applicant in a new job asking for a large, long business loan, "
            "with an overdrawn account and little savings."
        ),
        "inputs": {
            "credit_amount": 8000,
            "duration_months": 36,
            "installment_rate_pct": 4,
            "purpose": "Business",
            "credit_history": "Existing credits paid duly till now",
            "checking_status": "< 0 DM",
            "savings_status": "< 100 DM",
            "existing_credits": 1,
            "other_debtors": "None",
            "other_installment_plans": "None",
            "employment_since": "< 1 year",
            "job": "Skilled employee / official",
            "age_years": 23,
            "housing": "Rent",
            "residence_since": 1,
            "property_magnitude": "Unknown / no property",
            "num_dependents": 1,
            "personal_status": "Female: divorced/separated/married",
            "own_telephone": "None",
            "foreign_worker": "Yes",
        },
    },
    "renovation": {
        "name": "Sample C — Home Repair Loan",
        "description": (
            "A renter with a few years in their job borrowing a medium amount for repairs, "
            "with a low checking balance and some savings."
        ),
        "inputs": {
            "credit_amount": 4200,
            "duration_months": 24,
            "installment_rate_pct": 3,
            "purpose": "Repairs",
            "credit_history": "Existing credits paid duly till now",
            "checking_status": "0 to < 200 DM",
            "savings_status": "100 to < 500 DM",
            "existing_credits": 2,
            "other_debtors": "None",
            "other_installment_plans": "Bank",
            "employment_since": "1 to < 4 years",
            "job": "Skilled employee / official",
            "age_years": 34,
            "housing": "Rent",
            "residence_since": 2,
            "property_magnitude": "Car or other",
            "num_dependents": 2,
            "personal_status": "Male: single",
            "own_telephone": "Yes, registered",
            "foreign_worker": "Yes",
        },
    },
}

SAMPLE_NOTE = (
    "This is a fictional educational example, not a real person. "
    "You can change any detail before running the analysis."
)
