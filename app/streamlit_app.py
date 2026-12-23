"""
CrediScore AI — Beginner-friendly Credit Risk Assessment & Explainable ML Studio

Entry point: sets up the page, theme and six-page navigation. The ML backend lives in
src/ (prediction, explainability, risk scoring, database, PDF) and is used unchanged.
Each page is a small module in app/ui/pages/.
"""

import os
import sys

import streamlit as st

# Resolve project root dynamically (works both in Google Colab/Drive and locally)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

st.set_page_config(
    page_title="CrediScore AI — Credit Risk Assessment",
    page_icon="🏦",
    layout="wide",
)

from app.ui import theme, state  # noqa: E402
from app.ui.pages import home, assessment, analysis, models, history, insights  # noqa: E402

theme.inject_css()
state.init_state()

pages = {
    "home": st.Page(home.render, title="Home", icon=":material/home:", url_path="home", default=True),
    "assessment": st.Page(assessment.render, title="Start Assessment", icon=":material/edit_note:", url_path="assessment"),
    "analysis": st.Page(analysis.render, title="Risk Analysis", icon=":material/insights:", url_path="risk-analysis"),
    "models": st.Page(models.render, title="Explore AI Models", icon=":material/compare_arrows:", url_path="models"),
    "history": st.Page(history.render, title="Assessment History", icon=":material/history:", url_path="history"),
    "insights": st.Page(insights.render, title="Model Insights", icon=":material/bar_chart:", url_path="insights"),
}
state.register_pages(pages)

nav = st.navigation(list(pages.values()), position="top")

nav.run()
