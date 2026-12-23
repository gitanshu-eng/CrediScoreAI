"""
CrediScore AI — India localization of the UCI Statlog (German Credit) benchmark.

No new data is added. The 1,000 original records are relabelled 1-to-1:
  * credit_amount is converted from Deutsche Mark to Indian Rupees at a fixed,
    illustrative rate of 1 DM = ₹50 (integer amounts, so the conversion is exact);
  * European categorical labels are renamed to Indian banking equivalents
    (bracket boundaries are converted at the same ₹50 rate);
  * the `foreign_worker` column is renamed `residency_status`.

Every mapping is one-to-one, so class counts, row order and the information the
models see are unchanged. Category *order* is preserved too (see
`localized_category_order`), which keeps the one-hot column order — and therefore
the trained models — identical to the original.

Run `python -m src.localization` once to convert dataset/processed/X_train.csv and
X_test.csv in place. It refuses to run on data that is already localized.
"""

from __future__ import annotations

import os
import sys

import pandas as pd

DM_TO_INR = 50

COLUMN_RENAMES = {"foreign_worker": "residency_status"}

# Original label -> Indian label, per (original) column. Columns not listed keep their labels.
CATEGORY_MAPS: dict[str, dict[str, str]] = {
    "checking_status": {
        "< 0 DM": "< ₹0 (Overdraft)",
        "0 to < 200 DM": "₹0 to < ₹10,000",
        ">= 200 DM / salary assignment": "≥ ₹10,000 / Salary Account",
        "No checking account": "No Bank Account",
    },
    "savings_status": {
        "< 100 DM": "< ₹5,000",
        "100 to < 500 DM": "₹5,000 to < ₹25,000",
        "500 to < 1000 DM": "₹25,000 to < ₹50,000",
        ">= 1000 DM": "≥ ₹50,000 (FD/Savings)",
        "Unknown / no savings account": "Unknown / No Savings",
    },
    "property_magnitude": {
        "Building society savings / life insurance": "LIC / PPF / Mutual Funds",
        "Real estate": "Real Estate",
        "Car or other": "Car / Two-Wheeler / Other",
        "Unknown / no property": "No Known Property",
    },
    "other_installment_plans": {
        "Bank": "Bank / NBFC Loan",
        "Stores": "BNPL / Retail EMI",
        "None": "None",
    },
    "housing": {
        "Own": "Owned House",
        "Rent": "Rented",
        "For free": "Parental / Company Quarters",
    },
    "foreign_worker": {
        "Yes": "NRI / Non-Resident",
        "No": "Resident Indian",
    },
    "purpose": {
        "Radio / television": "Consumer Durables (TV / Electronics)",
        "Domestic appliances": "Home Appliances",
    },
    "own_telephone": {
        "Yes, registered": "Yes, Registered Phone",
    },
}


# Columns whose every label is renamed (partial maps only rename some labels).
FULLY_MAPPED = {
    "checking_status", "savings_status", "property_magnitude",
    "other_installment_plans", "housing", "foreign_worker",
}


def localize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Returns a localized copy of a feature DataFrame (original column layout in, renamed out)."""
    out = df.copy()
    unknown = []
    for col, mapping in CATEGORY_MAPS.items():
        if col not in out.columns:
            continue
        if col in FULLY_MAPPED:
            # Every value must be an original label; anything else means the data is
            # already localized or unexpected, and would otherwise be kept silently.
            unknown += [(col, v) for v in sorted(set(out[col].astype(str)) - set(mapping))]
        out[col] = out[col].map(lambda v, m=mapping: m.get(v, v))
    if unknown:
        raise ValueError(f"Unmapped or already-localized values found: {unknown[:5]}")
    if "credit_amount" in out.columns:
        out["credit_amount"] = (out["credit_amount"].astype(int) * DM_TO_INR).astype(int)
    return out.rename(columns=COLUMN_RENAMES)


def localized_category_order(original_categories: dict[str, list[str]]) -> dict[str, list[str]]:
    """
    Maps each original (alphabetically sorted) category list to Indian labels while
    keeping the same order, so OneHotEncoder columns line up with the original models.
    """
    order = {}
    for col, cats in original_categories.items():
        mapping = CATEGORY_MAPS.get(col, {})
        order[COLUMN_RENAMES.get(col, col)] = [mapping.get(c, c) for c in cats]
    return order


def format_inr(amount) -> str:
    """Formats a number with Indian digit grouping, e.g. 1250000 -> '₹12,50,000'."""
    try:
        value = int(round(float(amount)))
    except (TypeError, ValueError):
        return str(amount)
    sign = "-" if value < 0 else ""
    digits = str(abs(value))
    if len(digits) > 3:
        head, tail = digits[:-3], digits[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        digits = ",".join(groups) + "," + tail
    return f"{sign}₹{digits}"


def _main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    processed = os.path.join(root, "dataset/processed")
    for name in ("X_train.csv", "X_test.csv"):
        path = os.path.join(processed, name)
        df = pd.read_csv(path, keep_default_na=False)
        if "residency_status" in df.columns:
            sys.exit(f"{name} is already localized; nothing to do.")
        localize_dataframe(df).to_csv(path, index=False)
        print(f"Localized {name} ({len(df)} rows)")


if __name__ == "__main__":
    _main()
