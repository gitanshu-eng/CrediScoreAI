"""Model Insights & Performance — dataset overview, test metrics and limitations."""

import os

import altair as alt
import pandas as pd
import streamlit as st

from app.ui import theme
from app.ui.content import METRIC_INFO, LIMITATIONS
from app.ui.resources import load_dashboard_data, load_split_sizes, get_db, VIS_DIR

METRIC_KEYS = {
    "Accuracy": "accuracy",
    "Precision": "precision",
    "Recall": "recall",
    "F1-Score": "f1_score",
    "ROC-AUC": "roc_auc",
}

TECH_IMAGES = [
    ("01_target_and_numerical_eda.png", "Target distribution and numerical features"),
    ("02_categorical_risk_rates.png", "Bad-risk rate by category"),
    ("03_confusion_matrices.png", "Confusion matrices (test set)"),
    ("04_roc_curves_and_metric_comparison.png", "ROC curves and metric comparison"),
    ("05_global_feature_importance.png", "Global feature importance"),
]


def stat(label: str, value, sub: str = "") -> str:
    sub_html = f'<p style="margin-top:.2rem">{theme.esc(sub)}</p>' if sub else ""
    return (f'<div class="cs-card"><div class="cs-eyebrow">{theme.esc(label)}</div>'
            f'<div style="font-size:1.8rem;font-weight:700">{theme.esc(value)}</div>{sub_html}</div>')


def class_chart(good: int, bad: int) -> alt.Chart:
    df = pd.DataFrame({"Class": ["Good Credit Risk", "Bad Credit Risk"], "Records": [good, bad]})
    df["Share"] = df["Records"] / df["Records"].sum()
    base = alt.Chart(df).encode(y=alt.Y("Class:N", sort=None, title=None,
                                        axis=alt.Axis(labelColor=theme.TEXT, labelFontSize=13, ticks=False, domain=False)))
    bars = base.mark_bar(cornerRadiusEnd=4, height=26).encode(
        x=alt.X("Records:Q", title=None, axis=alt.Axis(labelColor=theme.MUTED, gridColor="#22304d", domain=False, tickCount=4)),
        color=alt.Color("Class:N", scale=alt.Scale(domain=["Good Credit Risk", "Bad Credit Risk"],
                                                   range=[theme.GOOD, theme.CRITICAL]), legend=None),
        tooltip=["Class", "Records", alt.Tooltip("Share:Q", format=".0%")],
    )
    text = base.mark_text(align="left", dx=6, color=theme.TEXT).encode(
        x="Records:Q", text=alt.Text("Records:Q"))
    return (bars + text).properties(height=120).configure_view(stroke=None).configure(background="transparent")


def metrics_chart(df_long: pd.DataFrame) -> alt.Chart:
    domain = list(theme.MODEL_COLORS.keys())
    return (
        alt.Chart(df_long)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Metric:N", sort=list(METRIC_KEYS), title=None,
                    axis=alt.Axis(labelAngle=0, labelColor=theme.TEXT, labelFontSize=12, ticks=False, domain=False)),
            xOffset=alt.XOffset("Model:N", sort=domain),
            y=alt.Y("Value:Q", scale=alt.Scale(domain=[0, 1]), title=None,
                    axis=alt.Axis(labelColor=theme.MUTED, gridColor="#22304d", domain=False, format=".1f")),
            color=alt.Color("Model:N", scale=alt.Scale(domain=domain, range=list(theme.MODEL_COLORS.values())),
                            legend=alt.Legend(orient="top", title=None, labelColor=theme.TEXT)),
            tooltip=["Model", "Metric", alt.Tooltip("Value:Q", format=".3f")],
        )
        .properties(height=280)
        .configure_view(stroke=None)
        .configure(background="transparent")
    )


def render():
    raw_df, eval_metrics = load_dashboard_data()
    split = load_split_sizes()
    good = int((raw_df["risk_target"] == 0).sum())
    bad = int((raw_df["risk_target"] == 1).sum())
    n_features = raw_df.shape[1] - 1

    st.title("Model Insights & Performance")
    st.write("How the models were trained and how well they performed on applicants they had never seen.")

    # --- Dataset overview --------------------------------------------------
    st.subheader("Dataset overview")
    c = st.columns(4)
    c[0].markdown(stat("Dataset", "UCI Statlog", "Credit benchmark, adapted to INR"), unsafe_allow_html=True)
    c[1].markdown(stat("Records", f"{len(raw_df):,}", "Historical loan applicants"), unsafe_allow_html=True)
    c[2].markdown(stat("Features", n_features, "Inputs used by every model"), unsafe_allow_html=True)
    c[3].markdown(stat("Train / Test split", f"{split['train']} / {split['test']}", "Stratified 80 / 20 split"),
                  unsafe_allow_html=True)
    st.write("")
    st.markdown("**Good vs Bad Credit Risk in the dataset**")
    st.altair_chart(class_chart(good, bad), width="stretch")
    st.caption(f"{good / len(raw_df):.0%} of applicants were labelled Good Credit Risk and {bad / len(raw_df):.0%} "
               "Bad Credit Risk. The models use balanced class weights so the smaller Bad Risk group is not ignored.")

    # --- Model performance ---------------------------------------------------
    st.subheader("Model performance")
    n_test = eval_metrics["test_samples"]
    rows, long_rows = [], []
    for m_name, m in eval_metrics["models"].items():
        cm = m["confusion_matrix"]
        row = {"Model": m_name}
        for label, key in METRIC_KEYS.items():
            row[label] = m[key]
            long_rows.append({"Model": m_name, "Metric": label, "Value": m[key]})
        row["Missed bad-risk cases"] = cm["fn"]
        row["False alarms"] = cm["fp"]
        rows.append(row)
    perf = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)

    st.altair_chart(metrics_chart(pd.DataFrame(long_rows)), width="stretch")
    num = st.column_config.NumberColumn
    st.dataframe(
        perf, hide_index=True, width="stretch",
        column_config={
            **{k: num(k, help=METRIC_INFO[k], format="%.3f") for k in METRIC_KEYS},
            "Missed bad-risk cases": num("Missed bad-risk cases", help="Actual bad-risk applicants the model classified as Good (false negatives)."),
            "False alarms": num("False alarms", help="Actual good-risk applicants the model classified as Bad (false positives)."),
        },
    )
    cd = eval_metrics["class_distribution"]
    st.caption(f"Evaluated on {n_test} unseen test applicants ({cd['good_risk_0']} Good Risk, {cd['bad_risk_1']} Bad Risk). "
               "Sorted by ROC-AUC.")

    # --- Understanding evaluation -------------------------------------------
    st.subheader("Understanding model evaluation")
    cols = st.columns(len(METRIC_INFO))
    for col, (name, text) in zip(cols, METRIC_INFO.items()):
        with col:
            theme.card(name, text)
    st.write("")
    theme.note("<b>Why recall matters here.</b> Missing a bad-risk applicant is usually more costly for a lender "
               "than a false alarm, so this project looks closely at recall for the Bad Risk class alongside the "
               "overall ROC-AUC.")

    # --- App usage -----------------------------------------------------------
    st.subheader("Assessments run in this app")
    hist = get_db().get_history(limit=500)
    if len(hist) > 0:
        counts = hist["risk_category"].value_counts().reindex(
            ["Low Risk (Prime)", "Medium Risk (Near-Prime)", "High Risk (Sub-Prime)"], fill_value=0)
        u = st.columns(4)
        u[0].markdown(stat("Saved assessments", len(hist)), unsafe_allow_html=True)
        for col, (cat, n) in zip(u[1:], counts.items()):
            col.markdown(stat(cat, int(n)), unsafe_allow_html=True)
    else:
        st.info("No assessments saved yet.")
    st.write("")

    # --- Technical charts ---------------------------------------------------
    with st.expander("Technical charts from model training", icon=":material/science:"):
        for fname, caption in TECH_IMAGES:
            path = os.path.join(VIS_DIR, fname)
            if os.path.exists(path):
                st.image(path, caption=caption, width="stretch")

    # --- Limitations ---------------------------------------------------------
    st.subheader("Model limitations")
    st.markdown("\n".join(f"- {item}" for item in LIMITATIONS))
