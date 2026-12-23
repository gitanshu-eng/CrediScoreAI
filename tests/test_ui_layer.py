"""
CrediScore AI — Verification suite for the beginner-friendly UI layer.

Checks that the redesigned interface passes all 20 features unchanged to the existing
backend, that the plain-language layer never alters model output, that the documented
decision threshold matches the saved models, and that the full Streamlit flow
(sample applicant -> analysis -> model comparison -> history -> PDF) runs without errors.

Run with:  python tests/test_ui_layer.py      (or: python -m pytest tests/test_ui_layer.py)
"""

import os
import sys
import tempfile

import joblib
import numpy as np
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.prediction import CreditRiskPredictor, MODEL_REGISTRY
from src.explainability import CreditRiskExplainer
from src.pdf_report import generate_assessment_pdf
from src.risk_scoring import calculate_credit_score, classify_risk_category
from src.localization import localize_dataframe, format_inr
from src.database import PredictionDatabase
from app.ui.content import (
    ALL_FIELDS, FIELDS, STEPS, DECISION_THRESHOLD, describe_factors, result_summary, split_encoded_feature,
)
from app.ui.samples import SAMPLE_APPLICANTS

MODELS_DIR = os.path.join(PROJECT_ROOT, "models/saved_models")
predictor = CreditRiskPredictor(MODELS_DIR)
schema = predictor.schema
X_train = pd.read_csv(os.path.join(PROJECT_ROOT, "dataset/processed/X_train.csv"), keep_default_na=False)
X_test = pd.read_csv(os.path.join(PROJECT_ROOT, "dataset/processed/X_test.csv"), keep_default_na=False)


def _explainer(model_name):
    pipe = joblib.load(os.path.join(MODELS_DIR, MODEL_REGISTRY[model_name]))
    return CreditRiskExplainer(pipe, X_train, model_name)


def test_wizard_covers_all_20_features_once():
    expected = set(schema["numerical_features"]) | set(schema["categorical_features"])
    assert len(expected) == 20
    assert len(ALL_FIELDS) == 20 and set(ALL_FIELDS) == expected
    assert len(STEPS) == 3
    assert all(f in FIELDS for f in ALL_FIELDS)


def test_friendly_option_labels_match_schema_values():
    for feature, meta in FIELDS.items():
        if "options" in meta:
            assert set(meta["options"]) == set(schema["categorical_features"][feature]), feature
        if meta["widget"] == "select":
            assert feature in schema["categorical_features"], feature
        else:
            assert feature in schema["numerical_features"], feature


def test_every_encoded_feature_translates():
    cat_cols = list(schema["categorical_features"])
    for encoded in schema["transformed_feature_names"]:
        feature, category = split_encoded_feature(encoded, cat_cols)
        assert feature in FIELDS, encoded
        if category is not None:
            assert category in schema["categorical_features"][feature], encoded


def test_samples_are_valid_and_scored_by_the_live_model():
    assert len(SAMPLE_APPLICANTS) >= 2
    scores = set()
    for sample in SAMPLE_APPLICANTS.values():
        inputs = sample["inputs"]
        assert set(inputs) == set(ALL_FIELDS)
        for m_name in MODEL_REGISTRY:
            res = predictor.predict(inputs, model_name=m_name)
            assert res["validation_warnings"] == [], (sample["name"], res["validation_warnings"])
            assert 300 <= res["credit_score"] <= 900
        scores.add(predictor.predict(inputs)["credit_score"])
    assert len(scores) > 1, "Sample profiles should represent different situations"


def test_documented_decision_threshold_matches_saved_models():
    for m_name, fname in MODEL_REGISTRY.items():
        pipe = joblib.load(os.path.join(MODELS_DIR, fname))
        proba = pipe.predict_proba(X_test)
        pred = pipe.predict(X_test)
        # Bad Risk only when P(bad) > P(good); exact ties go to Good Risk.
        assert np.array_equal(pred, (proba[:, 1] > proba[:, 0]).astype(int)), m_name
        clear = np.abs(proba[:, 1] - DECISION_THRESHOLD) > 1e-9
        assert np.array_equal(pred[clear], (proba[clear, 1] > DECISION_THRESHOLD).astype(int)), m_name
        ties = ~clear
        assert np.all(pred[ties] == 0), m_name


def test_plain_language_layer_preserves_model_output():
    inputs = SAMPLE_APPLICANTS["first_time"]["inputs"]
    for m_name in MODEL_REGISTRY:
        before = predictor.predict(inputs, model_name=m_name)
        input_df, _ = predictor.validate_and_prepare_input(inputs)
        exp = _explainer(m_name).explain_applicant(input_df, top_n=8)
        plain = describe_factors(exp, inputs, schema)
        after = predictor.predict(inputs, model_name=m_name)
        assert before == after
        assert len(plain) == len(exp["top_factors"]) == 8
        for p, raw in zip(plain, exp["top_factors"]):
            assert p["feature"] == raw["feature"]
            assert p["shap_value"] == raw["shap_value"]
            assert p["increases_risk"] == (raw["direction"] == "Increases Risk")
        # Score, category and class shown in the summary come straight from the backend.
        assert calculate_credit_score(before["bad_risk_probability"]) == before["credit_score"]
        assert classify_risk_category(before["credit_score"])["category"] == before["risk_category"]
        text = result_summary(before)
        assert str(before["credit_score"]) in text and before["predicted_label"] in text


def test_absent_one_hot_factor_is_described_as_absent():
    inputs = SAMPLE_APPLICANTS["established"]["inputs"]
    exp = {"top_factors": [
        {"feature": "purpose_Business", "shap_value": -0.2, "direction": "Decreases Risk"},
        {"feature": "purpose_Car (used)", "shap_value": -0.4, "direction": "Decreases Risk"},
    ]}
    absent, present = describe_factors(exp, inputs, schema)
    assert "not" in absent["title"] and "Car (used)" in absent["detail"]
    assert "not" not in present["title"]


def test_pdf_with_and_without_plain_language():
    inputs = SAMPLE_APPLICANTS["renovation"]["inputs"]
    res = predictor.predict(inputs)
    input_df, _ = predictor.validate_and_prepare_input(inputs)
    exp = _explainer("Logistic Regression").explain_applicant(input_df, top_n=8)
    plain = describe_factors(exp, inputs, schema)
    for pdf in (generate_assessment_pdf(inputs, res, exp), generate_assessment_pdf(inputs, res, exp, plain_factors=plain)):
        assert pdf[:4] == b"%PDF" and len(pdf) > 1000


def test_streamlit_end_to_end_flow():
    from streamlit.testing.v1 import AppTest

    with tempfile.TemporaryDirectory() as tmp:
        os.environ["CREDISCORE_DB_PATH"] = os.path.join(tmp, "ui_test.db")
        try:
            at = AppTest.from_file(os.path.join(PROJECT_ROOT, "app/streamlit_app.py"), default_timeout=180)
            at.run()
            assert not at.exception, at.exception

            def click(label):
                [b for b in at.button if b.label == label][0].click().run()
                assert not at.exception, (label, at.exception)

            click("Try Sample Applicant")
            assert at.title[0].value == "Start Assessment"
            assert at.session_state["applicant"] == SAMPLE_APPLICANTS["established"]["inputs"]

            click("Analyze Applicant")
            assert at.title[0].value == "Risk Analysis"
            ui_pred = at.session_state["last_pred"]
            direct = predictor.predict(SAMPLE_APPLICANTS["established"]["inputs"], model_name="Logistic Regression")
            assert ui_pred == direct, "UI result must equal the direct backend prediction"
            assert len(at.session_state["last_exp"]["top_factors"]) == 8

            click("View Assessment History")
            assert at.title[0].value == "Assessment History"
            click("Open in Risk Analysis")  # only offered when the recomputed score matches the stored one
            assert at.title[0].value == "Risk Analysis"
            assert at.session_state["last_from_history"] is True
            assert at.session_state["last_pred"] == direct

            click("Compare Across Models")
            assert at.title[0].value == "Explore AI Models"
            click("See detailed model performance")
            assert at.title[0].value == "Model Insights & Performance"

            from src.database import PredictionDatabase
            hist = PredictionDatabase(os.environ["CREDISCORE_DB_PATH"]).get_history()
            assert len(hist) == 1 and hist.iloc[0]["credit_score"] == direct["credit_score"]
        finally:
            os.environ.pop("CREDISCORE_DB_PATH", None)


def test_processed_data_is_exact_relabel_of_original_uci_data():
    raw = pd.read_csv(os.path.join(PROJECT_ROOT, "dataset/raw/german_credit_raw.csv"), keep_default_na=False)
    localized = localize_dataframe(raw.drop(columns=["risk_target"]))
    y = pd.concat([pd.read_csv(os.path.join(PROJECT_ROOT, f"dataset/processed/{n}.csv"))["risk_target"]
                   for n in ("y_train", "y_test")], ignore_index=True)
    processed = pd.concat([X_train, X_test], ignore_index=True).assign(risk_target=y)
    expected = localized.assign(risk_target=raw["risk_target"])
    key = lambda df: sorted(map(tuple, df[list(processed.columns)].astype(str).values))
    assert key(expected) == key(processed), "Processed CSVs must be a 1-to-1 relabel of the raw UCI rows"
    assert processed["credit_amount"].min() == raw["credit_amount"].min() * 50
    assert not any("DM" in str(v) for col in schema["categorical_features"].values() for v in col)


def test_credit_score_formula_and_bands():
    assert calculate_credit_score(0.0) == 900 and calculate_credit_score(1.0) == 300
    assert calculate_credit_score(-0.2) == 900 and calculate_credit_score(1.5) == 300
    assert calculate_credit_score(0.5) == 600
    cases = {900: "Low Risk (Prime)", 750: "Low Risk (Prime)", 749: "Medium Risk (Near-Prime)",
             650: "Medium Risk (Near-Prime)", 649: "High Risk (Sub-Prime)", 300: "High Risk (Sub-Prime)"}
    for score, band in cases.items():
        assert classify_risk_category(score)["category"] == band, score
    assert format_inr(115850) == "₹1,15,850" and format_inr(1250000) == "₹12,50,000"


def test_legacy_database_is_preserved_not_deleted():
    import sqlite3

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "old.db")
        conn = sqlite3.connect(path)
        conn.execute("CREATE TABLE prediction_history (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, "
                     "model_used TEXT, predicted_label TEXT, risk_score REAL, risk_category TEXT, "
                     "bad_risk_probability REAL, applicant_inputs_json TEXT)")
        conn.execute("INSERT INTO prediction_history VALUES (1, 't', 'Logistic Regression', 'Good Credit Risk', "
                     "7.4, 'Low Risk', 0.074, '{}')")
        conn.commit()
        conn.close()
        db = PredictionDatabase(path)
        assert db.get_history().empty
        conn = sqlite3.connect(path)
        assert conn.execute("SELECT COUNT(*) FROM prediction_history_legacy_dm").fetchone()[0] == 1
        conn.close()


TESTS = [
    test_processed_data_is_exact_relabel_of_original_uci_data,
    test_credit_score_formula_and_bands,
    test_legacy_database_is_preserved_not_deleted,
    test_wizard_covers_all_20_features_once,
    test_friendly_option_labels_match_schema_values,
    test_every_encoded_feature_translates,
    test_samples_are_valid_and_scored_by_the_live_model,
    test_documented_decision_threshold_matches_saved_models,
    test_plain_language_layer_preserves_model_output,
    test_absent_one_hot_factor_is_described_as_absent,
    test_pdf_with_and_without_plain_language,
    test_streamlit_end_to_end_flow,
]

if __name__ == "__main__":
    for i, t in enumerate(TESTS, start=1):
        t()
        print(f"✅ [{i}/{len(TESTS)}] {t.__name__}")
    print(f"\n🎉 ALL {len(TESTS)} UI LAYER TESTS PASSED!")
