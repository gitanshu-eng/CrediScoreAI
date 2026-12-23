"""
CrediScore AI — Phase 8: Automated End-to-End Verification Suite
Tests model loading, valid/missing/invalid inputs on the localized Indian (INR) schema,
the 300–900 CIBIL-style credit score, prediction stability, SHAP explainability,
SQLite history, and ReportLab PDF export.
"""

import os
import sys
import tempfile
import joblib
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.prediction import CreditRiskPredictor, MODEL_REGISTRY
from src.explainability import CreditRiskExplainer
from src.database import PredictionDatabase
from src.pdf_report import generate_assessment_pdf
from src.risk_scoring import calculate_credit_score, classify_risk_category

RISK_BANDS = {"Low Risk (Prime)", "Medium Risk (Near-Prime)", "High Risk (Sub-Prime)"}


def run_all_tests():
    models_dir = os.path.join(PROJECT_ROOT, "models/saved_models")
    X_train = pd.read_csv(os.path.join(PROJECT_ROOT, "dataset/processed/X_train.csv"), keep_default_na=False)
    X_test = pd.read_csv(os.path.join(PROJECT_ROOT, "dataset/processed/X_test.csv"), keep_default_na=False)

    predictor = CreditRiskPredictor(models_dir)
    sample_valid = X_test.iloc[0].to_dict()

    # The payload must use the localized Indian schema (INR amounts, Indian banking labels).
    assert "residency_status" in sample_valid and "foreign_worker" not in sample_valid
    assert sample_valid["checking_status"] in predictor.schema["categorical_features"]["checking_status"]
    assert "DM" not in "".join(str(v) for v in sample_valid.values())
    assert predictor.schema["numerical_features"]["credit_amount"]["min"] == 13800.0  # 276 DM × ₹50

    # Test 1: Model Loading (all 3 models)
    for m_name in MODEL_REGISTRY.keys():
        pipe = predictor.load_model(m_name)
        assert pipe is not None, f"Failed to load {m_name}"
    print("✅ [1/8] Model Loading Test Passed (Logistic Regression, Random Forest, Decision Tree)")

    # Test 2: Valid Applicant Input
    res = predictor.predict(sample_valid, model_name="Logistic Regression")
    assert isinstance(res["credit_score"], int) and 300 <= res["credit_score"] <= 900
    assert res["credit_score"] == calculate_credit_score(res["bad_risk_probability"])
    assert res["risk_category"] in RISK_BANDS
    assert res["risk_category"] == classify_risk_category(res["credit_score"])["category"]
    assert len(res["validation_warnings"]) == 0
    print(f"✅ [2/8] Valid Input Test Passed (Credit Score: {res['credit_score']} / 900, Band: {res['risk_category']})")

    # Test 3: Missing Input Values (Graceful Imputation + Warnings)
    missing_input = sample_valid.copy()
    missing_input["credit_amount"] = None
    missing_input["checking_status"] = ""
    res_miss = predictor.predict(missing_input, model_name="Logistic Regression")
    assert 300 <= res_miss["credit_score"] <= 900
    assert len(res_miss["validation_warnings"]) == 2
    print("✅ [3/8] Missing Input Imputation Test Passed (2 warnings logged, no crash)")

    # Test 4: Invalid Input Type (Clean ValueError)
    invalid_input = sample_valid.copy()
    invalid_input["duration_months"] = "invalid_text"
    caught = False
    try:
        predictor.predict(invalid_input)
    except ValueError:
        caught = True
    assert caught, "Expected ValueError for non-numeric duration_months"
    print("✅ [4/8] Invalid Input Guard Test Passed (ValueError raised cleanly)")

    # Test 5: Prediction Stability (Deterministic across repeated runs)
    scores = [predictor.predict(sample_valid, model_name="Logistic Regression")["credit_score"] for _ in range(5)]
    assert len(set(scores)) == 1, f"Non-deterministic predictions detected: {scores}"
    print(f"✅ [5/8] Prediction Stability Test Passed (5/5 identical scores: {scores[0]})")

    # Test 6: SHAP Explainability
    lr_pipe = joblib.load(os.path.join(models_dir, "logistic_regression.joblib"))
    explainer = CreditRiskExplainer(lr_pipe, X_train, "Logistic Regression")
    exp = explainer.explain_applicant(X_test.iloc[[0]], top_n=8)
    assert len(exp["top_factors"]) == 8
    print("✅ [6/8] SHAP Explainability Test Passed (Top-8 factors generated)")

    # Test 7: SQLite Prediction History (Isolated temp DB)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = PredictionDatabase(os.path.join(tmpdir, "test_history.db"))
        row_id = tmp_db.log_prediction(sample_valid, res)
        hist = tmp_db.get_history(limit=10)
        assert row_id == 1 and len(hist) == 1
        assert hist.iloc[0]["model_used"] == "Logistic Regression"
    print("✅ [7/8] SQLite Prediction History Test Passed (Insert & Read verified)")

    # Test 8: PDF Export (Valid PDF header & non-empty bytes)
    pdf_bytes = generate_assessment_pdf(sample_valid, res, exp)
    assert isinstance(pdf_bytes, bytes) and len(pdf_bytes) > 1000
    assert pdf_bytes[:4] == b"%PDF", "Output is not a valid PDF document"
    print(f"✅ [8/8] PDF Report Export Test Passed ({len(pdf_bytes)/1024:.1f} KB, valid %PDF header)")

    print("\n🎉 ALL 8 CREDISCORE AI VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
