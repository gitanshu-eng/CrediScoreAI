"""Risk Analysis — the beginner-friendly result page for the latest assessment."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.pdf_report import generate_assessment_pdf
from src.risk_scoring import SCORE_MIN, SCORE_MAX, NEAR_PRIME_MIN, PRIME_MIN
from app.ui import theme, state
from app.ui.content import SHAP_PRIMER, describe_factors, result_summary
from app.ui.resources import load_resources
from app.ui.samples import SAMPLE_APPLICANTS
from app.ui.state import REVIEW_STEP


def technical_shap_chart(exp: dict, model_used: str):
    """The original local SHAP bar chart (technical feature names), styled for the dark theme."""
    fac_df = pd.DataFrame(exp["top_factors"]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    fig.patch.set_facecolor(theme.SURFACE)
    ax.set_facecolor(theme.SURFACE)
    bar_colors = [theme.CRITICAL if v >= 0 else theme.GOOD for v in fac_df["shap_value"]]
    ax.barh(fac_df["feature"], fac_df["shap_value"], color=bar_colors, height=0.6)
    ax.axvline(0, color=theme.MUTED, linewidth=0.8)
    ax.set_xlabel("SHAP Contribution (Red = Increases Risk | Green = Decreases Risk)", color=theme.MUTED)
    ax.set_title(f"Local SHAP Explanation — {model_used} ({exp['explainer_type']})", color=theme.TEXT)
    ax.tick_params(colors=theme.MUTED, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="x", color="#22304d", linewidth=0.6)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return fig


def empty_state():
    st.title("Risk Analysis")
    st.info("No assessment yet. Complete the guided form or try a sample applicant to see a result here.")
    c1, c2, _ = st.columns([1, 1, 2])
    if c1.button("Start Assessment", type="primary", width="stretch"):
        state.reset_applicant()
        state.go("assessment")
    if c2.button("Try Sample Applicant", width="stretch"):
        sample = SAMPLE_APPLICANTS["established"]
        state.set_applicant(sample["inputs"], source=sample["name"], step=REVIEW_STEP)
        state.go("assessment")


def render():
    ss = st.session_state
    if not state.has_result():
        empty_state()
        return

    predictor, _ = load_resources()
    pred, exp, inputs = ss["last_pred"], ss["last_exp"], ss["last_inputs"]
    plain = describe_factors(exp, inputs, predictor.schema)
    assessment_id = ss.get("last_assessment_id")

    st.title("Risk Analysis")
    if ss.get("last_from_history"):
        theme.note(f"<b>Assessment #{assessment_id} from history.</b> The result and explanation were "
                   "recomputed from the stored applicant details with the same model, and the score "
                   "matches the stored score. It has not been logged again.")
        st.write("")
    elif assessment_id:
        st.caption(f"Assessment #{assessment_id} · saved to Assessment History")

    # --- Main result -------------------------------------------------------
    category = pred["risk_category"]
    with st.container(border=True):
        theme.md(
            '<div class="cs-eyebrow">CIBIL-Style Credit Score (300–900)</div>'
            f'<div style="display:flex;align-items:center;gap:1rem;flex-wrap:wrap">'
            f'<div class="cs-score">{pred["credit_score"]}<span> / {SCORE_MAX}</span></div>{theme.risk_badge(category)}</div>'
            + theme.score_gauge(pred["credit_score"])
            + theme.key_values([
                ("Credit Score", f'{pred["credit_score"]} / {SCORE_MAX}'),
                ("Risk Band", theme.esc(category)),
                ("Predicted Class", theme.esc(pred["predicted_label"])),
                ("Model Used", theme.esc(pred["model_used"])),
            ])
        )
        st.write("")
        st.write(result_summary(pred))

    if pred.get("validation_warnings"):
        st.warning("Some inputs needed attention and were handled automatically:\n\n- "
                   + "\n- ".join(pred["validation_warnings"]))

    # --- Score explanation -------------------------------------------------
    st.subheader("What does the score mean?")
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.write("Like a CIBIL score, a higher score is better: it means the model estimates lower credit "
                 "risk based on the applicant's input profile.")
        st.write(f"The score re-expresses the model's bad-risk estimate on a {SCORE_MIN}–{SCORE_MAX} scale "
                 f"(score = {SCORE_MAX} − estimate × 600). It is not an official CIBIL or RBI credit bureau "
                 "score, and it is not a calibrated real-world probability of default.")
    with c2:
        theme.md(
            '<div class="cs-card">'
            '<div class="cs-eyebrow">Prototype risk bands</div>'
            f'<p style="margin:.3rem 0">{theme.risk_badge("Low Risk (Prime)")} &nbsp;{PRIME_MIN} – {SCORE_MAX}</p>'
            f'<p style="margin:.3rem 0">{theme.risk_badge("Medium Risk (Near-Prime)")} &nbsp;{NEAR_PRIME_MIN} – {PRIME_MIN - 1}</p>'
            f'<p style="margin:.3rem 0">{theme.risk_badge("High Risk (Sub-Prime)")} &nbsp;{SCORE_MIN} – {NEAR_PRIME_MIN - 1}</p>'
            '</div>'
        )

    # --- Why -----------------------------------------------------------------
    st.subheader("Why did the model predict this result?")
    st.caption(SHAP_PRIMER)
    up = [f for f in plain if f["increases_risk"]]
    down = [f for f in plain if not f["increases_risk"]]
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(f"**Factors that raised the risk estimate** ({len(up)})")
        if up:
            theme.md("".join(theme.factor_card(f) for f in up))
        else:
            st.caption("None of the top factors raised the risk estimate.")
    with right:
        st.markdown(f"**Factors that lowered the risk estimate** ({len(down)})")
        if down:
            theme.md("".join(theme.factor_card(f) for f in down))
        else:
            st.caption("None of the top factors lowered the risk estimate.")
    st.caption("Shows the 8 most influential inputs. Relative influence compares each factor with the "
               "strongest one in this list. A factor marked \u201cnot\u201d describes an option the applicant "
               "does not have: the model also learns from which options do not apply.")

    with st.expander("View Technical SHAP Explanation", icon=":material/science:"):
        fig = technical_shap_chart(exp, pred["model_used"])
        st.pyplot(fig)
        plt.close(fig)
        tech = pd.DataFrame(exp["top_factors"])[["feature", "shap_value", "direction"]]
        tech["plain_language"] = [f["title"] for f in plain]
        st.dataframe(tech, hide_index=True, width="stretch",
                     column_config={"shap_value": st.column_config.NumberColumn("shap_value", format="%.4f")})
        st.caption(f"Explainer: {exp['explainer_type']} · Base value (expected model output): {exp['base_value']} · "
                   f"Raw bad-risk estimate: {pred['bad_risk_probability']} (uncalibrated) · "
                   f"Band rule: {pred['threshold_rule']}")
        st.caption(exp["limitation_note"])

    # --- Actions -------------------------------------------------------------
    st.subheader("Next steps")
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        pdf_bytes = generate_assessment_pdf(inputs, pred, exp, plain_factors=plain)
        st.download_button(
            "Download Assessment Report",
            data=pdf_bytes,
            file_name=f"CrediScoreAI_Report_{pred['credit_score']}_{pred['risk_tier'].replace('-', '')}.pdf",
            mime="application/pdf",
            type="primary",
            icon=":material/download:",
            width="stretch",
        )
    with a2:
        if st.button("Compare Across Models", icon=":material/compare_arrows:", width="stretch"):
            state.go("models")
    with a3:
        if st.button("Assess Another Applicant", icon=":material/person_add:", width="stretch"):
            state.reset_applicant()
            state.go("assessment")
    with a4:
        if st.button("View Assessment History", icon=":material/history:", width="stretch"):
            state.go("history")
    st.caption(pred["disclaimer"])
