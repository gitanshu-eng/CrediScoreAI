"""
CrediScore AI — Regenerate the static charts in assets/visualisations/ from the
localized (INR) dataset and the saved models.

Adapted from the chart cells of notebooks/01_dataset_exploration.ipynb, with local
paths, ₹ labels and the 300–900 credit score. Run:  python scripts/regenerate_visualisations.py
"""

import os
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_auc_score, roc_curve

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.explainability import CreditRiskExplainer  # noqa: E402
from src.prediction import CreditRiskPredictor  # noqa: E402
from src.training import MODEL_FILES, evaluate, load_split  # noqa: E402

MODELS_DIR = os.path.join(PROJECT_ROOT, "models/saved_models")
VIS_DIR = os.path.join(PROJECT_ROOT, "assets/visualisations")
os.makedirs(VIS_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")
plt.rcParams["font.family"] = "DejaVu Sans"  # has the ₹ glyph

X_train, X_test, y_train, y_test = load_split()
df = pd.concat([X_train.assign(risk_target=y_train.values), X_test.assign(risk_target=y_test.values)], ignore_index=True)
label_order = ["Good Risk (0)", "Bad Risk (1)"]
palette_map = {"Good Risk (0)": "#2ecc71", "Bad Risk (1)": "#e74c3c"}
plot_df = df.copy()
plot_df["risk_label"] = plot_df["risk_target"].map({0: label_order[0], 1: label_order[1]})
plot_df["credit_amount_lakh"] = plot_df["credit_amount"] / 1e5


def save(name: str) -> None:
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, name), dpi=150)
    plt.close()
    print("saved", name)


# 01 — Target balance & numerical features
counts = df["risk_target"].value_counts().sort_index()
pct = (counts / len(df) * 100).round(2)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("CrediScore AI — Target Balance & Key Numerical Features (INR)", fontsize=14, fontweight="bold")
sns.barplot(x=label_order, y=[counts[0], counts[1]], hue=label_order, palette=palette_map, legend=False, ax=axes[0, 0])
axes[0, 0].set_title("Target Class Distribution (Class Imbalance Check)")
axes[0, 0].set_ylabel("Applicant Count")
axes[0, 0].set_ylim(0, counts.max() + 90)
for i, (c, p) in enumerate(zip(counts, pct)):
    axes[0, 0].text(i, c + 18, f"{c} ({p}%)", ha="center", fontweight="bold")
sns.boxplot(data=plot_df, x="risk_label", y="credit_amount_lakh", order=label_order, hue="risk_label",
            palette=palette_map, legend=False, ax=axes[0, 1])
axes[0, 1].set_title("Loan Amount (₹ lakh) vs. Credit Risk")
axes[0, 1].set_xlabel("")
axes[0, 1].set_ylabel("Loan Amount (₹ lakh)")
sns.boxplot(data=plot_df, x="risk_label", y="duration_months", order=label_order, hue="risk_label",
            palette=palette_map, legend=False, ax=axes[1, 0])
axes[1, 0].set_title("Loan Tenure (Months) vs. Credit Risk")
axes[1, 0].set_xlabel("")
axes[1, 0].set_ylabel("Tenure (Months)")
sns.histplot(data=plot_df, x="age_years", hue="risk_label", hue_order=label_order, bins=20, kde=True,
             palette=palette_map, ax=axes[1, 1])
axes[1, 1].set_title("Applicant Age Distribution by Credit Risk")
axes[1, 1].set_xlabel("Age (Years)")
save("01_target_and_numerical_eda.png")

# 02 — Categorical bad-risk rates
fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
fig.suptitle("CrediScore AI — Categorical Bad Risk Rates", fontsize=14, fontweight="bold")
titles = {"checking_status": "Salary / Bank Account Balance", "credit_history": "Repayment Track Record"}
for ax, col in zip(axes, ["checking_status", "credit_history"]):
    rate = df.groupby(col)["risk_target"].agg(["count", "mean"]).reset_index()
    rate["bad_risk_pct"] = rate["mean"] * 100
    rate = rate.sort_values("bad_risk_pct", ascending=False)
    sns.barplot(data=rate, y=col, x="bad_risk_pct", hue=col, palette="Reds_r", legend=False, ax=ax)
    ax.set_title(f"Bad Risk (%) by {titles[col]}")
    ax.set_xlabel("Bad Risk Percentage (%)")
    ax.set_ylabel("")
    ax.set_xlim(0, 80)
    for bar, (_, row) in zip(ax.patches, rate.iterrows()):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{row['bad_risk_pct']:.1f}% (n={int(row['count'])})", va="center", fontsize=9)
save("02_categorical_risk_rates.png")

# 03 / 04 — Confusion matrices, ROC curves, metric comparison (saved models)
pipes = {name: joblib.load(os.path.join(MODELS_DIR, f)) for name, f in MODEL_FILES.items()}
metrics = evaluate(pipes, X_test, y_test)["models"]
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
fig.suptitle(f"CrediScore AI — Test Set Confusion Matrices (n = {len(y_test)})", fontsize=14, fontweight="bold")
for ax, name in zip(axes, ["Logistic Regression", "Decision Tree", "Random Forest"]):
    cm = metrics[name]["confusion_matrix"]
    sns.heatmap([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=label_order, yticklabels=label_order, annot_kws={"size": 13, "weight": "bold"}, ax=ax)
    ax.set_title(name, fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
save("03_confusion_matrices.png")

colors = {"Logistic Regression": "#2980b9", "Decision Tree": "#e67e22", "Random Forest": "#27ae60"}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.8))
fig.suptitle("CrediScore AI — ROC Curves & Model Performance Comparison", fontsize=14, fontweight="bold")
for name, pipe in pipes.items():
    prob = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, prob)
    ax1.plot(fpr, tpr, lw=2.2, color=colors[name], label=f"{name} (AUC = {roc_auc_score(y_test, prob):.4f})")
ax1.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.7, label="Random Baseline (AUC = 0.5000)")
ax1.set_title("Receiver Operating Characteristic (ROC) Curve", fontsize=12, fontweight="bold")
ax1.set_xlabel("False Positive Rate (Good Applicants Flagged as Risky)")
ax1.set_ylabel("True Positive Rate / Recall (Bad Applicants Caught)")
ax1.legend(loc="lower right")
rows = [{"Model": n, "Metric": lbl, "Score": metrics[n][k]}
        for n in metrics for lbl, k in [("Accuracy", "accuracy"), ("Precision (Bad)", "precision"),
                                        ("Recall (Bad)", "recall"), ("F1-Score", "f1_score"), ("ROC-AUC", "roc_auc")]]
sns.barplot(data=pd.DataFrame(rows), x="Metric", y="Score", hue="Model", palette=colors, ax=ax2)
ax2.set_title("Key Evaluation Metrics Across Models", fontsize=12, fontweight="bold")
ax2.set_ylim(0, 1.05)
ax2.set_xlabel("")
ax2.legend(title="Model", loc="lower right")
for container in ax2.containers:
    ax2.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
save("04_roc_curves_and_metric_comparison.png")

# 05 / 06 — Global importance & local SHAP
lr_exp = CreditRiskExplainer(pipes["Logistic Regression"], X_train, "Logistic Regression")
rf_exp = CreditRiskExplainer(pipes["Random Forest"], X_train, "Random Forest")
lr_g, rf_g = lr_exp.get_global_importance(top_n=12), rf_exp.get_global_importance(top_n=12)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 6))
fig.suptitle("CrediScore AI — Global Feature Importance (Top 12)", fontsize=14, fontweight="bold")
lr_colors = ["#e74c3c" if w > 0 else "#2ecc71" for w in lr_g["signed_weight"]]
ax1.barh(lr_g["feature"][::-1], lr_g["signed_weight"][::-1], color=lr_colors[::-1])
ax1.axvline(0, color="black", linewidth=0.8)
ax1.set_title("Logistic Regression (Signed Coefficients)\nRed = Increases Risk | Green = Decreases Risk",
              fontsize=11, fontweight="bold")
ax1.set_xlabel("Standardized Coefficient Weight")
ax2.barh(rf_g["feature"][::-1], rf_g["importance"][::-1], color="#2980b9")
ax2.set_title("Random Forest (Gini Feature Importance)", fontsize=11, fontweight="bold")
ax2.set_xlabel("Relative Importance")
save("05_global_feature_importance.png")

predictor = CreditRiskPredictor(MODELS_DIR)
fig, axes = plt.subplots(1, 2, figsize=(17, 5.5))
fig.suptitle("CrediScore AI — Applicant-Level SHAP Explanations (Logistic Regression)", fontsize=14, fontweight="bold")
for ax, (idx, title) in zip(axes, [(2, "Test Applicant #2"), (1, "Test Applicant #1")]):
    row_df = X_test.iloc[[idx]]
    pred = predictor.predict(row_df.iloc[0].to_dict(), model_name="Logistic Regression")
    fac = pd.DataFrame(lr_exp.explain_applicant(row_df, top_n=8)["top_factors"]).iloc[::-1]
    ax.barh(fac["feature"], fac["shap_value"], color=["#e74c3c" if v > 0 else "#2ecc71" for v in fac["shap_value"]])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(f"{title}\nCredit Score: {pred['credit_score']} / 900 ({pred['risk_category']})",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("SHAP Contribution (Log-Odds Impact on Bad Risk)")
save("06_shap_applicant_explanation.png")
