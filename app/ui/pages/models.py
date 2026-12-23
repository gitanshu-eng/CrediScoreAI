"""Explore AI Models — the three models explained simply, compared on one applicant."""

import altair as alt
import pandas as pd
import streamlit as st

from src.prediction import MODEL_REGISTRY
from src.risk_scoring import SCORE_MIN, SCORE_MAX, NEAR_PRIME_MIN, PRIME_MIN
from app.ui import theme, state
from app.ui.content import MODEL_INFO, METRIC_INFO, DECISION_SCORE
from app.ui.resources import load_resources, load_dashboard_data
from app.ui.samples import SAMPLE_APPLICANTS

CURRENT = "Current assessment"


def comparison_rows(inputs: dict, eval_metrics: dict) -> pd.DataFrame:
    """Live predictions from every saved model (existing predictor) + stored test metrics."""
    predictor, _ = load_resources()
    rows = []
    for m_name in MODEL_REGISTRY:
        r = predictor.predict(inputs, model_name=m_name)
        m = eval_metrics["models"][m_name]
        rows.append({
            "Model": m_name,
            "Predicted Class": r["predicted_label"],
            "Credit Score": r["credit_score"],
            "Risk Band": r["risk_category"],
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1-Score": m["f1_score"],
            "ROC-AUC": m["roc_auc"],
        })
    return pd.DataFrame(rows)


def score_chart(df: pd.DataFrame) -> alt.Chart:
    domain = list(theme.MODEL_COLORS.keys())
    rng = list(theme.MODEL_COLORS.values())
    base = alt.Chart(df).encode(
        y=alt.Y("Model:N", sort=domain, title=None, axis=alt.Axis(labelColor=theme.TEXT, labelFontSize=13, labelLimit=220, ticks=False, domain=False)),
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=22, clip=True).encode(
        x=alt.X("Credit Score:Q", scale=alt.Scale(domain=[SCORE_MIN, SCORE_MAX], zero=False),
                title="CIBIL-style credit score (300–900, higher = lower risk)",
                axis=alt.Axis(values=[SCORE_MIN, DECISION_SCORE, NEAR_PRIME_MIN, PRIME_MIN, SCORE_MAX],
                              labelColor=theme.MUTED, titleColor=theme.MUTED, gridColor="#22304d", domain=False)),
        x2=alt.datum(SCORE_MIN),
        color=alt.Color("Model:N", scale=alt.Scale(domain=domain, range=rng), legend=None),
        tooltip=["Model", "Credit Score", "Risk Band", "Predicted Class"],
    )
    labels = base.mark_text(align="left", dx=6, color=theme.TEXT, fontSize=12).encode(
        x="Credit Score:Q", text=alt.Text("Credit Score:Q", format=".0f"),
    )
    rules_df = pd.DataFrame({
        "x": [DECISION_SCORE, NEAR_PRIME_MIN, PRIME_MIN],
        "label": ["Class threshold", "Sub-Prime | Near-Prime", "Near-Prime | Prime"],
    })
    rules = alt.Chart(rules_df).mark_rule(strokeDash=[4, 4], color=theme.MUTED).encode(
        x="x:Q", tooltip=[alt.Tooltip("label:N", title="Boundary"), alt.Tooltip("x:Q", title="Score")]
    )
    return (rules + bars + labels).properties(height=170).configure_view(stroke=None).configure(background="transparent")


def render():
    ss = st.session_state
    _, eval_metrics = load_dashboard_data()

    st.title("Explore AI Models")
    st.write("CrediScore AI includes three different machine learning models. All three learned from the "
             "same 800 historical applicants, but each one learns patterns in its own way.")

    cols = st.columns(3)
    for col, (name, info) in zip(cols, MODEL_INFO.items()):
        with col:
            theme.md(
                f'<div class="cs-card"><div class="cs-eyebrow">'
                f'<span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:{theme.MODEL_COLORS[name]};margin-right:6px"></span>'
                f'Model</div><h4>{theme.esc(name)}</h4><p>{theme.esc(info["summary"])}</p>'
                f'<p style="margin-top:.6rem"><b style="color:{theme.TEXT}">How it works:</b> {theme.esc(info["analogy"])}</p>'
                f'<p style="margin-top:.6rem"><b style="color:{theme.TEXT}">In this project:</b> {theme.esc(info["strength"])}</p></div>'
            )

    st.subheader("Compare the models on one applicant")
    options = ([CURRENT] if state.has_result() else []) + [s["name"] for s in SAMPLE_APPLICANTS.values()]
    pick = st.selectbox("Applicant to compare", options,
                        help="Comparing a sample here does not save anything to the history.")
    if pick == CURRENT:
        inputs = ss["last_inputs"]
    else:
        inputs = next(s["inputs"] for s in SAMPLE_APPLICANTS.values() if s["name"] == pick)
        st.caption("Fictional educational example.")

    df = comparison_rows(inputs, eval_metrics)
    st.altair_chart(score_chart(df), width="stretch")
    st.caption(f"Dashed lines mark the risk-band boundaries ({NEAR_PRIME_MIN} and {PRIME_MIN}) and the score of "
               f"{DECISION_SCORE:.0f}, below which a model predicts Bad Credit Risk.")

    pct = st.column_config.NumberColumn
    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        column_config={
            "Credit Score": pct("Credit Score", help="This model's CIBIL-style credit score for the applicant (300–900, higher = lower risk).", format="%d"),
            "Predicted Class": st.column_config.TextColumn("Predicted Class", help="Good or Bad Credit Risk, from this model's classification threshold."),
            "Accuracy": pct("Accuracy", help=METRIC_INFO["Accuracy"] + " (unseen test set, n = 200)", format="%.3f"),
            "Precision": pct("Precision", help=METRIC_INFO["Precision"], format="%.3f"),
            "Recall": pct("Recall", help=METRIC_INFO["Recall"], format="%.3f"),
            "F1-Score": pct("F1-Score", help=METRIC_INFO["F1-Score"], format="%.3f"),
            "ROC-AUC": pct("ROC-AUC", help=METRIC_INFO["ROC-AUC"], format="%.3f"),
        },
    )
    st.caption("Credit scores are live predictions for the selected applicant. Accuracy, precision, recall, "
               "F1 and ROC-AUC are fixed results from 200 unseen test applicants. Hover a column header for its meaning.")

    with st.expander("What do these metrics mean?", icon=":material/help:"):
        for name, text in METRIC_INFO.items():
            st.markdown(f"**{name}** — {text}")

    st.subheader("Why does each model predict differently?")
    st.write(
        "Different algorithms learn different patterns from the same dataset. Logistic Regression learns "
        "one weight per input and adds them up, so each input has a steady, one-directional effect. A "
        "Decision Tree learns a short list of yes/no rules, so a small change in one input can move an "
        "applicant onto a different branch. A Random Forest averages many trees, which smooths out the "
        "rules of any single tree."
    )
    st.write(
        "Because of this, the models can disagree, especially for applicants near a boundary. "
        "Disagreement is a useful signal that the profile is not clear-cut, not a sign that one "
        "model is broken."
    )
    if st.button("See detailed model performance", icon=":material/bar_chart:"):
        state.go("insights")
