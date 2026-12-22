"""
CrediScore AI — Interactive Credit Risk Assessment & Explainability Studio
Covers all 10 finalized features using trained Scikit-learn pipelines, SHAP, SQLite, and ReportLab.
"""

import os
import sys
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# Resolve project root dynamically (works both in Google Colab/Drive and locally)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.prediction import CreditRiskPredictor, MODEL_REGISTRY, DEFAULT_MODEL
from src.explainability import CreditRiskExplainer
from src.database import PredictionDatabase
from src.pdf_report import generate_assessment_pdf

MODELS_DIR = os.path.join(PROJECT_ROOT, "models/saved_models")
RAW_CSV_PATH = os.path.join(PROJECT_ROOT, "dataset/raw/german_credit_raw.csv")
TRAIN_CSV_PATH = os.path.join(PROJECT_ROOT, "dataset/processed/X_train.csv")
EVAL_JSON_PATH = os.path.join(PROJECT_ROOT, "reports/evaluation/test_evaluation_metrics.json")
DB_PATH = os.path.join(PROJECT_ROOT, "database/predictions.db")

st.set_page_config(
    page_title="CrediScore AI — Credit Risk Assessment",
    page_icon="🏦",
    layout="wide",
)


@st.cache_resource
def load_resources():
    X_train = pd.read_csv(TRAIN_CSV_PATH, keep_default_na=False)
    y_train = pd.read_csv(os.path.join(PROJECT_ROOT, 'dataset/processed/y_train.csv'))['risk_target']

    # Verify saved models match the server's scikit-learn version; re-fit in ~1s if mismatched
    try:
        for fname in MODEL_REGISTRY.values():
            joblib.load(os.path.join(MODELS_DIR, fname))
    except Exception:
        from sklearn.pipeline import Pipeline
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.ensemble import RandomForestClassifier
        from src.preprocessing import build_preprocessor

        clfs = {
            'logistic_regression.joblib': LogisticRegression(C=0.5, class_weight='balanced', max_iter=1000, random_state=42),
            'decision_tree.joblib': DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, class_weight='balanced', random_state=42),
            'random_forest.joblib': RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=5, class_weight='balanced', random_state=42, n_jobs=-1),
        }
        for fname, clf in clfs.items():
            pipe = Pipeline([('preprocessor', build_preprocessor(True)), ('classifier', clf)])
            pipe.fit(X_train, y_train)
            joblib.dump(pipe, os.path.join(MODELS_DIR, fname))

    predictor = CreditRiskPredictor(MODELS_DIR)
    explainers = {}
    for m_name, fname in MODEL_REGISTRY.items():
        pipe = joblib.load(os.path.join(MODELS_DIR, fname))
        explainers[m_name] = CreditRiskExplainer(pipe, X_train, m_name)
    return predictor, explainers


@st.cache_data
def load_dashboard_data():
    raw_df = pd.read_csv(RAW_CSV_PATH, keep_default_na=False)
    with open(EVAL_JSON_PATH, "r") as f:
        eval_metrics = json.load(f)
    return raw_df, eval_metrics


predictor, explainers = load_resources()
raw_df, eval_metrics = load_dashboard_data()
db = PredictionDatabase(DB_PATH)
schema = predictor.schema

# Header
st.title("🏦 CrediScore AI — Credit Risk Assessment Prototype")
st.caption(
    "Educational Machine Learning prototype trained on the UCI Statlog German Credit Dataset. "
    "Not an official credit score or automated lending decision system."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Risk Assessment & Report",
    "⚖️ Multi-Model Comparison",
    "📊 Analytics Dashboard",
    "🕒 Prediction History",
])

# ==============================================================================
# TAB 1: APPLICANT FORM, PREDICTION, RISK SCORE, SHAP & PDF EXPORT
# ==============================================================================
with tab1:
    st.subheader("Applicant Information Form")
    selected_model = st.selectbox(
        "Select Machine Learning Model",
        options=list(MODEL_REGISTRY.keys()),
        index=list(MODEL_REGISTRY.keys()).index(DEFAULT_MODEL),
        help="Logistic Regression is the default recommended model based on Phase 4 unseen test evaluation.",
    )

    with st.form("applicant_form"):
        col1, col2, col3 = st.columns(3)
        user_inputs = {}

        num_meta = schema["numerical_features"]
        cat_meta = schema["categorical_features"]

        with col1:
            st.markdown("**Loan & Financial Details**")
            user_inputs["credit_amount"] = st.number_input(
                "Credit Amount (DM)",
                min_value=int(num_meta["credit_amount"]["min"]),
                max_value=int(num_meta["credit_amount"]["max"]),
                value=int(num_meta["credit_amount"]["median"]),
            )
            user_inputs["duration_months"] = st.slider(
                "Loan Duration (Months)",
                min_value=int(num_meta["duration_months"]["min"]),
                max_value=int(num_meta["duration_months"]["max"]),
                value=int(num_meta["duration_months"]["median"]),
            )
            user_inputs["installment_rate_pct"] = st.slider(
                "Installment Rate (% of Disposable Income)", 1, 4, 3
            )
            user_inputs["checking_status"] = st.selectbox(
                "Checking Account Status", cat_meta["checking_status"]
            )
            user_inputs["savings_status"] = st.selectbox(
                "Savings Account Status", cat_meta["savings_status"]
            )
            user_inputs["purpose"] = st.selectbox("Loan Purpose", cat_meta["purpose"])
            user_inputs["other_installment_plans"] = st.selectbox(
                "Other Installment Plans", cat_meta["other_installment_plans"]
            )

        with col2:
            st.markdown("**Credit History & Obligations**")
            user_inputs["credit_history"] = st.selectbox(
                "Credit History", cat_meta["credit_history"]
            )
            user_inputs["existing_credits"] = st.slider(
                "Existing Credits at This Bank", 1, 4, 1
            )
            user_inputs["other_debtors"] = st.selectbox(
                "Other Debtors / Guarantors", cat_meta["other_debtors"]
            )
            user_inputs["property_magnitude"] = st.selectbox(
                "Property Ownership", cat_meta["property_magnitude"]
            )
            user_inputs["housing"] = st.selectbox("Housing Status", cat_meta["housing"])
            user_inputs["residence_since"] = st.slider(
                "Present Residence Duration (Years)", 1, 4, 2
            )

        with col3:
            st.markdown("**Employment & Applicant Profile**")
            user_inputs["employment_since"] = st.selectbox(
                "Employment Duration", cat_meta["employment_since"]
            )
            user_inputs["job"] = st.selectbox("Job Qualification", cat_meta["job"])
            user_inputs["age_years"] = st.slider(
                "Age (Years)",
                min_value=int(num_meta["age_years"]["min"]),
                max_value=int(num_meta["age_years"]["max"]),
                value=int(num_meta["age_years"]["median"]),
            )
            user_inputs["num_dependents"] = st.slider("Number of Dependents", 1, 2, 1)
            user_inputs["personal_status"] = st.selectbox(
                "Personal Status (Dataset Feature)", cat_meta["personal_status"]
            )
            user_inputs["own_telephone"] = st.selectbox(
                "Registered Telephone", cat_meta["own_telephone"]
            )
            user_inputs["foreign_worker"] = st.selectbox(
                "Foreign Worker (Dataset Feature)", cat_meta["foreign_worker"]
            )

        submitted = st.form_submit_button("🔍 Assess Credit Risk", type="primary", use_container_width=True)

    if submitted:
        pred = predictor.predict(user_inputs, model_name=selected_model)
        input_df, _ = predictor.validate_and_prepare_input(user_inputs)
        exp = explainers[selected_model].explain_applicant(input_df, top_n=8)

        # Log to SQLite Prediction History
        db.log_prediction(user_inputs, pred)

        # Save in session state for PDF export & Tab 2 comparison
        st.session_state["last_inputs"] = user_inputs
        st.session_state["last_pred"] = pred
        st.session_state["last_exp"] = exp

    if "last_pred" in st.session_state:
        pred = st.session_state["last_pred"]
        exp = st.session_state["last_exp"]
        last_inputs = st.session_state["last_inputs"]

        st.divider()
        st.subheader("Loan Risk Assessment Report")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Prototype Risk Score", f"{pred['risk_score']} / 100")
        m2.metric("Risk Category", pred["risk_category"])
        m3.metric("Predicted Class", pred["predicted_label"])
        m4.metric("Model Used", pred["model_used"])

        st.info(f"**Threshold Rule:** `{pred['threshold_rule']}` — {pred['interpretation']}")

        # Local SHAP Chart
        st.markdown("#### Prediction Explainability (Top Contributing Factors via SHAP)")
        fac_df = pd.DataFrame(exp["top_factors"]).iloc[::-1]
        fig, ax = plt.subplots(figsize=(9, 4.2))
        bar_colors = ["#e74c3c" if v >= 0 else "#2ecc71" for v in fac_df["shap_value"]]
        ax.barh(fac_df["feature"], fac_df["shap_value"], color=bar_colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("SHAP Contribution (Red = Increases Risk | Green = Decreases Risk)")
        ax.set_title(f"Local SHAP Explanation — {pred['model_used']} ({exp['explainer_type']})")
        plt.tight_layout()
        st.pyplot(fig)

        st.caption(f"⚠️ {exp['limitation_note']}")
        st.caption(f"ℹ️ {pred['disclaimer']}")

        # Feature 10: PDF Export
        pdf_bytes = generate_assessment_pdf(last_inputs, pred, exp)
        st.download_button(
            label="📄 Export Loan Risk Assessment Report (PDF)",
            data=pdf_bytes,
            file_name=f"CrediScoreAI_Report_{pred['risk_category'].replace(' ', '_')}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

# ==============================================================================
# TAB 2: MULTI-MODEL COMPARISON
# ==============================================================================
with tab2:
    st.subheader("Multiple ML Model Comparison (Unseen Test Set, n = 200)")
    rows = []
    for m_name, m_data in eval_metrics["models"].items():
        cm = m_data["confusion_matrix"]
        rows.append({
            "Model": m_name,
            "Accuracy": m_data["accuracy"],
            "Precision (Bad)": m_data["precision"],
            "Recall (Bad)": m_data["recall"],
            "F1-Score": m_data["f1_score"],
            "ROC-AUC": m_data["roc_auc"],
            "False Negatives (Missed Defaults)": cm["fn"],
            "False Positives (False Alarms)": cm["fp"],
        })
    comp_df = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    if "last_inputs" in st.session_state:
        st.markdown("#### Live Comparison on Current Applicant")
        live_rows = []
        for m_name in MODEL_REGISTRY.keys():
            r = predictor.predict(st.session_state["last_inputs"], model_name=m_name)
            live_rows.append({
                "Model": m_name,
                "Risk Score (0–100)": r["risk_score"],
                "Risk Category": r["risk_category"],
                "Predicted Class": r["predicted_label"],
                "Bad-Risk Prob (Uncalibrated)": r["bad_risk_probability"],
            })
        st.dataframe(pd.DataFrame(live_rows), use_container_width=True, hide_index=True)
    else:
        st.info("Submit an applicant in Tab 1 to compare all 3 models on that applicant in real time.")

# ==============================================================================
# TAB 3: ANALYTICS DASHBOARD
# ==============================================================================
with tab3:
    st.subheader("Dataset & Application Analytics Dashboard")
    hist_df = db.get_history(limit=500)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset Records", len(raw_df))
    c2.metric("Good Risk (0)", int((raw_df["risk_target"] == 0).sum()))
    c3.metric("Bad Risk (1)", int((raw_df["risk_target"] == 1).sum()))
    c4.metric("Logged App Predictions", len(hist_df))

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Dataset Target Distribution**")
        dist = raw_df["risk_target"].map({0: "Good Risk (0)", 1: "Bad Risk (1)"}).value_counts()
        st.bar_chart(dist)
    with col_b:
        st.markdown("**Logged App Risk Category Distribution**")
        if len(hist_df) > 0:
            st.bar_chart(hist_df["risk_category"].value_counts())
        else:
            st.info("No predictions logged yet.")

# ==============================================================================
# TAB 4: PREDICTION HISTORY (SQLITE)
# ==============================================================================
with tab4:
    st.subheader("Stored Prediction History (SQLite)")
    hist_df = db.get_history(limit=200)
    if len(hist_df) > 0:
        display_cols = ["id", "timestamp", "model_used", "risk_score", "risk_category", "predicted_label"]
        st.dataframe(hist_df[display_cols], use_container_width=True, hide_index=True)
    else:
        st.info("No predictions stored yet. Run an assessment in Tab 1 to log it.")
