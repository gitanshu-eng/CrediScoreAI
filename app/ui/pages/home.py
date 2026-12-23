"""Home — what CrediScore AI is, how it works, and where to start."""

import streamlit as st

from app.ui import theme, state
from app.ui.content import DISCLAIMER
from app.ui.samples import SAMPLE_APPLICANTS
from app.ui.state import REVIEW_STEP

WORKFLOW = [
    ("form", "Enter details", "Applicant enters financial information in a short guided form."),
    ("shield", "Check the data", "The system validates the answers and prepares them for the model."),
    ("cpu", "AI analysis", "Machine learning models analyse the applicant's profile."),
    ("gauge", "Credit score", "The system generates a CIBIL-style credit score from 300 to 900."),
    ("search", "Explain why", "Explainable AI identifies the factors behind the result."),
    ("file", "Get the report", "You receive an assessment report you can download as a PDF."),
]


def render():
    theme.hero(
        "CrediScore AI",
        "AI-Powered Credit Risk Assessment & Explainable Machine Learning",
        "Explore how machine learning analyzes loan applicant profiles, predicts credit risk, "
        "and explains the factors behind its predictions.",
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Start New Assessment", type="primary", icon=":material/edit_note:", width="stretch"):
            state.reset_applicant()
            state.go("assessment")
    with c2:
        if st.button("Try Sample Applicant", icon=":material/person:", width="stretch"):
            sample = SAMPLE_APPLICANTS["established"]
            state.set_applicant(sample["inputs"], source=sample["name"], step=REVIEW_STEP)
            state.go("assessment")
    with c3:
        if st.button("Explore How AI Works", icon=":material/psychology:", width="stretch"):
            state.go("models")

    st.write("")
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("What is CrediScore AI?")
        st.write(
            "CrediScore AI is an educational machine learning application that analyzes a loan "
            "applicant's financial profile and predicts their credit risk. It generates a risk "
            "score, categorizes the predicted risk, and explains the factors influencing the "
            "model's prediction."
        )
    with right:
        st.subheader("What you get")
        st.markdown(
            "- A **CIBIL-style credit score from 300 to 900**, where higher means lower estimated risk\n"
            "- A **Prime, Near-Prime or Sub-Prime** risk band\n"
            "- A **plain-language explanation** of the factors behind the result\n"
            "- A side-by-side view of **three AI models** and a **PDF report**"
        )

    st.subheader("How it works")
    theme.workflow(WORKFLOW)

    st.subheader("About this project")
    theme.note(f"<b>Educational prototype.</b> {theme.esc(DISCLAIMER)}")
