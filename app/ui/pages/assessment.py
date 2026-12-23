"""Start Assessment — a guided four-step form covering all 20 original features."""

import streamlit as st

from src.prediction import MODEL_REGISTRY
from app.ui import theme, state
from app.ui.content import (
    FIELDS, STEPS, SENSITIVE_NOTE, CURRENCY_NOTE, MODEL_INFO, option_label, format_value,
)
from app.ui.resources import load_resources
from app.ui.samples import SAMPLE_APPLICANTS, SAMPLE_NOTE
from app.ui.state import REVIEW_STEP, widget_key

STEP_TITLES = [s["title"] for s in STEPS] + ["Review & Analyze"]


def ordered_options(feature: str, schema_options: list[str]) -> list[str]:
    """Show options in a natural order when one is defined; values stay the schema strings."""
    preferred = list(FIELDS[feature].get("options", {}).keys())
    if preferred and set(preferred) == set(schema_options):
        return preferred
    return list(schema_options)


def render_field(feature: str, schema: dict) -> None:
    ss = st.session_state
    meta = FIELDS[feature]
    key = widget_key(feature)
    if key not in ss:
        ss[key] = ss["applicant"][feature]

    label, help_text, kind = meta["label"], meta["help"], meta["widget"]
    if kind == "select":
        opts = ordered_options(feature, schema["categorical_features"][feature])
        st.selectbox(label, opts, key=key, help=help_text, format_func=lambda v, f=feature: option_label(f, v))
    else:
        bounds = schema["numerical_features"][feature]
        lo, hi = int(bounds["min"]), int(bounds["max"])
        if kind == "number":
            st.number_input(label, min_value=lo, max_value=hi, step=100, key=key, help=help_text)
        elif kind == "slider":
            st.slider(label, min_value=lo, max_value=hi, key=key, help=help_text)
        elif kind == "select_slider":
            st.select_slider(label, options=list(range(lo, hi + 1)), key=key, help=help_text)
        elif kind == "radio":
            st.radio(label, list(range(lo, hi + 1)), key=key, help=help_text, horizontal=True)
    ss["applicant"][feature] = ss[key]


def sample_bar() -> None:
    ss = st.session_state
    with st.expander("Use a fictional sample applicant", icon=":material/person:", expanded=False):
        st.caption(SAMPLE_NOTE)
        cols = st.columns(len(SAMPLE_APPLICANTS) + 1)
        for col, (key, sample) in zip(cols, SAMPLE_APPLICANTS.items()):
            with col:
                st.markdown(f"**{sample['name'].split(' — ')[1]}**")
                st.caption(sample["description"])
                if st.button("Load this sample", key=f"load_{key}", width="stretch"):
                    state.set_applicant(sample["inputs"], source=sample["name"], step=REVIEW_STEP)
                    st.rerun()
        with cols[-1]:
            st.markdown("**Blank form**")
            st.caption("Start again from typical values in the training data.")
            if st.button("Reset form", key="reset_form", width="stretch"):
                state.reset_applicant()
                st.rerun()
    if ss.get("applicant_source"):
        theme.note(f"<b>{theme.esc(ss['applicant_source'])}</b> is loaded. {theme.esc(SAMPLE_NOTE)}")
        st.write("")


def input_step(idx: int, schema: dict) -> None:
    step = STEPS[idx]
    st.markdown(f"#### Step {idx + 1} — {step['title']}")
    st.caption(step["intro"])
    if step["key"] == "loan":
        st.caption(CURRENCY_NOTE)
    if step["key"] == "profile":
        theme.note(f"<b>About sensitive fields.</b> {theme.esc(SENSITIVE_NOTE)}")
        st.write("")

    fields = step["fields"]
    c1, c2 = st.columns(2, gap="large")
    for i, feature in enumerate(fields):
        with (c1 if i % 2 == 0 else c2):
            render_field(feature, schema)

    st.write("")
    b1, _, b2 = st.columns([1, 2, 1])
    with b1:
        if idx > 0 and st.button("Back", icon=":material/arrow_back:", width="stretch"):
            st.session_state["wizard_step"] = idx - 1
            st.rerun()
    with b2:
        nxt = "Review details" if idx == len(STEPS) - 1 else f"Next: {STEPS[idx + 1]['title']}"
        if st.button(nxt, type="primary", icon=":material/arrow_forward:", width="stretch"):
            st.session_state["wizard_step"] = idx + 1
            st.rerun()


def review_step() -> None:
    ss = st.session_state
    st.markdown("#### Step 4 — Review & Analyze")
    st.caption("Check the details below. Use Edit to change any section, then choose a model and run the analysis.")

    for i, step in enumerate(STEPS):
        with st.container(border=True):
            h1, h2 = st.columns([4, 1])
            h1.markdown(f"**{step['title']}**")
            if h2.button("Edit", key=f"edit_{step['key']}", icon=":material/edit:", width="stretch"):
                ss["wizard_step"] = i
                st.rerun()
            cols = st.columns(2)
            for j, feature in enumerate(step["fields"]):
                cols[j % 2].markdown(
                    f"<span style='color:{theme.MUTED}'>{theme.esc(FIELDS[feature]['short'])}</span><br>"
                    f"{theme.esc(format_value(feature, ss['applicant'][feature]))}",
                    unsafe_allow_html=True,
                )

    st.markdown("##### Choose an AI model")
    models = list(MODEL_REGISTRY.keys())
    if "w_model" not in ss:
        ss["w_model"] = ss["selected_model"]
    choice = st.radio(
        "Machine learning model",
        models,
        key="w_model",
        horizontal=True,
        captions=[MODEL_INFO[m]["summary"] for m in models],
        label_visibility="collapsed",
    )
    ss["selected_model"] = choice
    st.caption("Logistic Regression is the recommended default: it scored best on unseen test data. "
               "You can compare all three models after the analysis.")

    st.write("")
    b1, _, b2 = st.columns([1, 2, 1])
    with b1:
        if st.button("Back", icon=":material/arrow_back:", width="stretch"):
            ss["wizard_step"] = len(STEPS) - 1
            st.rerun()
    with b2:
        if st.button("Analyze Applicant", type="primary", icon=":material/insights:", width="stretch"):
            try:
                with st.spinner("Running the model and computing the explanation…"):
                    state.run_assessment(dict(ss["applicant"]), choice)
            except ValueError as err:
                st.error(f"The applicant details could not be analysed: {err}")
                return
            state.go("analysis")


def render():
    predictor, _ = load_resources()
    schema = predictor.schema

    st.title("Start Assessment")
    st.write("Answer a few questions about a loan applicant in four short steps. "
             "Every field is pre-filled with a typical value from the training data, so you can change only what you know.")
    sample_bar()

    step = st.session_state["wizard_step"]
    theme.step_progress(STEP_TITLES, step)
    if step < REVIEW_STEP:
        input_step(step, schema)
    else:
        review_step()
