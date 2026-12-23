"""
CrediScore AI — Session state helpers and the single assessment entry point.

`run_assessment` is the only place the UI triggers a prediction. It calls the
existing backend (CreditRiskPredictor.predict, CreditRiskExplainer.explain_applicant,
PredictionDatabase.log_prediction) without changing inputs or outputs.
"""

from __future__ import annotations

import streamlit as st

from src.prediction import DEFAULT_MODEL
from app.ui.content import ALL_FIELDS, STEPS
from app.ui.resources import load_resources, load_form_defaults, get_db

WIDGET_PREFIX = "w_"
REVIEW_STEP = len(STEPS)  # steps 0..2 are input steps, 3 is Review & Analyze


def init_state() -> None:
    ss = st.session_state
    if "applicant" not in ss:
        ss["applicant"] = dict(load_form_defaults())
    ss.setdefault("wizard_step", 0)
    ss.setdefault("selected_model", DEFAULT_MODEL)
    ss.setdefault("applicant_source", None)  # None or sample display name


def widget_key(feature: str) -> str:
    return WIDGET_PREFIX + feature


def _clear_widget_keys() -> None:
    for feature in ALL_FIELDS:
        st.session_state.pop(widget_key(feature), None)


def set_applicant(inputs: dict, source: str | None, step: int = 0) -> None:
    """Replace the whole applicant profile (e.g. with a sample) and reset the widgets."""
    st.session_state["applicant"] = {f: inputs[f] for f in ALL_FIELDS}
    st.session_state["applicant_source"] = source
    st.session_state["wizard_step"] = step
    _clear_widget_keys()


def reset_applicant() -> None:
    set_applicant(load_form_defaults(), source=None, step=0)


def run_assessment(inputs: dict, model_name: str) -> dict:
    """Runs the existing ML pipeline, logs to SQLite and stores the result for the UI."""
    predictor, explainers = load_resources()
    pred = predictor.predict(inputs, model_name=model_name)
    input_df, _ = predictor.validate_and_prepare_input(inputs)
    exp = explainers[model_name].explain_applicant(input_df, top_n=8)
    assessment_id = get_db().log_prediction(inputs, pred)
    store_result(inputs, pred, exp, assessment_id, from_history=False)
    return pred


def store_result(inputs: dict, pred: dict, exp: dict, assessment_id, from_history: bool) -> None:
    ss = st.session_state
    ss["last_inputs"] = dict(inputs)
    ss["last_pred"] = pred
    ss["last_exp"] = exp
    ss["last_assessment_id"] = assessment_id
    ss["last_from_history"] = from_history


def has_result() -> bool:
    return "last_pred" in st.session_state


# ---------------------------------------------------------------------------
# Page navigation
# ---------------------------------------------------------------------------
_PAGES: dict = {}


def register_pages(pages: dict) -> None:
    _PAGES.clear()
    _PAGES.update(pages)


def go(page_key: str) -> None:
    st.switch_page(_PAGES[page_key])
