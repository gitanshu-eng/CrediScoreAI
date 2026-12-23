"""Assessment History — readable view of the existing SQLite prediction history."""

import json
from datetime import datetime

import pandas as pd
import streamlit as st

from src.pdf_report import generate_assessment_pdf
from src.prediction import MODEL_REGISTRY
from app.ui import theme, state
from app.ui.content import ALL_FIELDS, FIELDS, describe_factors, format_value
from app.ui.resources import load_resources, get_db

CATEGORIES = ["Low Risk (Prime)", "Medium Risk (Near-Prime)", "High Risk (Sub-Prime)"]
MAX_CARDS = 30


def nice_date(ts: str) -> str:
    try:
        dt = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return str(ts)
    return f"{dt.day} {dt:%B %Y}, {dt:%H:%M}"


def history_card(row) -> str:
    return (
        '<div class="cs-hist">'
        f'<div class="h"><span class="id">Assessment #{int(row["id"])}</span>{theme.risk_badge(row["risk_category"])}</div>'
        f'<div class="row"><span>Credit Score</span><span>{int(row["credit_score"])} / 900</span></div>'
        f'<div class="row"><span>Predicted Class</span><span>{theme.esc(row["predicted_label"])}</span></div>'
        f'<div class="row"><span>Model</span><span>{theme.esc(row["model_used"])}</span></div>'
        f'<div class="row"><span>Date</span><span>{theme.esc(nice_date(row["timestamp"]))}</span></div>'
        "</div>"
    )


def recompute(row) -> dict:
    """
    Re-runs the stored applicant inputs through the same model. The result is only
    used when it reproduces the stored score and class exactly, so nothing is invented.
    """
    try:
        inputs = json.loads(row["applicant_inputs_json"])
    except (TypeError, ValueError):
        return {"ok": False, "reason": "The stored applicant details could not be read."}
    if not isinstance(inputs, dict) or set(ALL_FIELDS) - set(inputs):
        return {"ok": False, "reason": "This record does not contain all 20 applicant details.", "inputs": inputs}
    if row["model_used"] not in MODEL_REGISTRY:
        return {"ok": False, "reason": f"The model '{row['model_used']}' is no longer available.", "inputs": inputs}

    predictor, explainers = load_resources()
    pred = predictor.predict(inputs, model_name=row["model_used"])
    if pred["credit_score"] != int(row["credit_score"]) or pred["predicted_label"] != row["predicted_label"]:
        return {
            "ok": False,
            "inputs": inputs,
            "reason": (
                f"Re-running these details today gives a score of {pred['credit_score']} instead of the stored "
                f"{int(row['credit_score'])}, so the saved models have changed since this assessment. "
                "The original explanation cannot be reproduced exactly, so no report is generated for it."
            ),
        }
    input_df, _ = predictor.validate_and_prepare_input(inputs)
    exp = explainers[row["model_used"]].explain_applicant(input_df, top_n=8)
    return {"ok": True, "inputs": inputs, "pred": pred, "exp": exp}


def detail_panel(row) -> None:
    rid = int(row["id"])
    st.markdown(f"#### Assessment #{rid}")
    st.caption(f"{nice_date(row['timestamp'])} · {row['model_used']} · "
               f"Credit score {int(row['credit_score'])} / 900 · {row['risk_category']} · {row['predicted_label']}")

    result = recompute(row)
    inputs = result.get("inputs")
    if isinstance(inputs, dict):
        table = pd.DataFrame(
            [{"Detail": FIELDS[f]["short"], "Value": format_value(f, inputs.get(f))} for f in ALL_FIELDS if f in inputs]
        )
        st.dataframe(table, hide_index=True, width="stretch", height=min(740, 38 + 35 * len(table)))

    if not result["ok"]:
        st.warning(result["reason"] + " New assessments can still be exported from the Risk Analysis page.")
        return

    predictor, _ = load_resources()
    plain = describe_factors(result["exp"], result["inputs"], predictor.schema)
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Open in Risk Analysis", type="primary", icon=":material/insights:", width="stretch", key=f"open_{rid}"):
            state.store_result(result["inputs"], result["pred"], result["exp"], rid, from_history=True)
            state.go("analysis")
    with c2:
        st.download_button(
            "Download Report",
            data=generate_assessment_pdf(result["inputs"], result["pred"], result["exp"], plain_factors=plain),
            file_name=f"CrediScoreAI_Assessment_{rid}.pdf",
            mime="application/pdf",
            icon=":material/download:",
            width="stretch",
            key=f"dl_{rid}",
        )
    st.caption("The report is regenerated from the stored applicant details; the recomputed score matches the stored score.")


def render():
    st.title("Assessment History")
    st.write("Every analysis is saved here automatically.")
    hist = get_db().get_history(limit=500)

    if hist.empty:
        st.info("No assessments saved yet. Run an assessment and it will appear here.")
        if st.button("Start Assessment", type="primary"):
            state.reset_applicant()
            state.go("assessment")
        return

    f1, f2 = st.columns(2)
    cats = f1.pills("Risk band", CATEGORIES, selection_mode="multi", default=CATEGORIES)
    models = f2.pills("ML model", list(MODEL_REGISTRY.keys()), selection_mode="multi",
                      default=list(MODEL_REGISTRY.keys()))
    view = hist[hist["risk_category"].isin(cats or []) & hist["model_used"].isin(models or [])]

    st.caption(f"Showing {min(len(view), MAX_CARDS)} of {len(view)} matching assessments "
               f"({len(hist)} saved in total), newest first.")
    if view.empty:
        st.info("No assessments match these filters.")
        return

    shown = view.head(MAX_CARDS)
    for start in range(0, len(shown), 3):
        cols = st.columns(3)
        for col, (_, row) in zip(cols, shown.iloc[start:start + 3].iterrows()):
            col.markdown(history_card(row), unsafe_allow_html=True)
        st.write("")

    with st.expander("Table view", icon=":material/table:"):
        table = view[["id", "timestamp", "model_used", "credit_score", "risk_category", "predicted_label"]].rename(columns={
            "id": "Assessment ID", "timestamp": "Date", "model_used": "Model Used", "credit_score": "Credit Score",
            "risk_category": "Risk Band", "predicted_label": "Predicted Class",
        })
        table["Date"] = table["Date"].map(nice_date)
        st.dataframe(table, hide_index=True, width="stretch")

    st.subheader("View full assessment")
    ids = view["id"].astype(int).tolist()
    pick = st.selectbox("Choose an assessment", ids, format_func=lambda i: f"Assessment #{i}")
    detail_panel(view[view["id"] == pick].iloc[0])

    st.caption("History is stored in a local SQLite database. On Streamlit Community Cloud it is reset "
               "whenever the app restarts.")
