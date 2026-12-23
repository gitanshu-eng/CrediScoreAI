# 🏦 CrediScore AI — Credit Risk Classification & Explainability Prototype

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://crediscore-ai.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/Explainable%20AI-SHAP-6B46C1?style=for-the-badge)](https://shap.readthedocs.io/)

**Live Application:** [https://crediscore-ai.streamlit.app/](https://crediscore-ai.streamlit.app/)

**CrediScore AI** is an end-to-end, explainable Machine Learning web application developed for the **CodeAlpha Machine Learning Internship (Task 1 — Credit Scoring Model)**. It evaluates loan applicant financial profiles across multiple classification models, computes an interpretable **300–900 CIBIL-style credit score** in **Indian Rupees (₹) and Indian banking terms**, explains every individual prediction using **SHAP (Explainable AI)**, logs assessments in **SQLite**, and exports applicant-level **PDF Loan Risk Assessment Reports** via **Streamlit**.

> **⚠️ Educational Prototype Disclaimer:** Educational ML prototype adapted from the UCI Credit benchmark into INR (1 DM ≈ ₹50) and Indian banking metrics. Not an official CIBIL or RBI credit bureau score, and must **not** be used for automated lending decisions.

---

## 🇮🇳 India Localization

No new data was added. The 1,000 records of the public **UCI Statlog (German Credit Data, 1994)** benchmark were relabelled one-to-one (`src/localization.py`):

* **Currency:** loan amounts converted from Deutsche Mark at a fixed, illustrative **1 DM = ₹50** (₹13,800 – ₹7,97,250).
* **Banking terms:** checking account → *Salary / Bank Account Balance* (`< ₹0 (Overdraft)`, `₹0 to < ₹10,000`, `≥ ₹10,000 / Salary Account`, `No Bank Account`); savings → *Savings / FD Balance*; building-society savings / life insurance → *LIC / PPF / Mutual Funds*; other installment plans → *Bank / NBFC Loan*, *BNPL / Retail EMI*; housing → *Owned House*, *Rented*, *Parental / Company Quarters*; foreign worker → *Residency status* (`NRI / Non-Resident`, `Resident Indian`).
* **Score:** a **300–900 CIBIL-style credit score** (higher = lower risk).

Because every mapping is one-to-one and the one-hot category order is preserved, the refit models give the same predictions as the originals (max probability difference < 1e-10).

**Limits of the relabelling:** the patterns are still those of 1994 German borrowers. Some renamed labels do not carry their Indian meaning. For example, *Residency status* replaces the foreign-worker field (96% of records were foreign workers, so most become "NRI"), and *No Bank Account* replaces "no checking account", which in this data has the lowest bad-risk rate.

---

## 📌 Project Overview & Architecture

Most credit scoring tutorials stop at printing an accuracy score in a notebook. **CrediScore AI** is engineered as a complete, modular ML system covering the full lifecycle:

1. **Leak-Free Preprocessing (`src/preprocessing.py`):** Stratified 80/20 train-test split (`800` train / `200` test) wrapped in a Scikit-learn `ColumnTransformer` + `Pipeline` (median/mode imputation, `StandardScaler` for numerical features, `OneHotEncoder(handle_unknown="ignore")` for categorical features) to prevent data leakage.
2. **Multi-Model Training & Selection:** Trains and evaluates **Logistic Regression**, **Random Forest**, and **Decision Tree** classifiers with `class_weight="balanced"` to address the dataset's 70/30 class imbalance.
3. **Prediction Intelligence (`src/prediction.py` & `src/risk_scoring.py`):** Validates incoming applicant inputs against `feature_schema.json`, gracefully imputes missing fields with warnings, rejects invalid types, and maps predicted probabilities to a transparent `300–900` credit score and risk band.
4. **Explainable AI (`src/explainability.py`):** Uses `shap.LinearExplainer` (for Logistic Regression) and `shap.TreeExplainer` (for tree models) to break down *why* an applicant received their exact score, alongside global feature importance.
5. **Beginner-Friendly Streamlit App (`app/streamlit_app.py` + `app/ui/`):** A six-page product interface (Home, Start Assessment, Risk Analysis, Explore AI Models, Assessment History, Model Insights) built on the same backend, with SQLite history (`src/database.py`) and ReportLab PDF generation (`src/pdf_report.py`).

---

## 🧭 Beginner-Friendly Interface

The app is designed so someone with no Machine Learning or finance background can use it:

| Page | What it does |
|---|---|
| **Home** | Explains the project in plain language, shows a six-step "How it works" flow, and offers *Start New Assessment*, *Try Sample Applicant* and *Explore How AI Works*. |
| **Start Assessment** | A guided 4-step form (Loan Details → Financial Background → Applicant Profile → Review & Analyze) covering all 20 original features, with tooltips for every field. Three fictional sample applicants can be loaded and edited. |
| **Risk Analysis** | Score gauge, risk category, predicted class and model used, with a dynamic plain-language explanation. SHAP factors appear as readable cards ("raised" vs "lowered" the risk estimate); the original technical SHAP chart is kept under *View Technical SHAP Explanation*. |
| **Explore AI Models** | Explains each model simply and compares all three on the current or a sample applicant, alongside their test metrics (with tooltips). |
| **Assessment History** | Readable assessment cards with risk-category and model filters. A stored assessment can be reopened or re-exported as a PDF only when re-running its stored inputs reproduces the stored score exactly. |
| **Model Insights** | Dataset overview, model performance, metric explanations and model limitations. |

The plain-language layer is presentation only: it never changes the inputs, the credit score formula, the risk bands or the classification threshold. `tests/test_ui_layer.py` checks this.

---

## ✨ Key Features (All 10 Implemented)

1. **Applicant Information Form:** Structured 3-column Streamlit UI aligned with all 20 dataset features (loan details, credit history, employment & applicant profile).
2. **Credit Risk Classification:** Classifies applicants into `Good Credit Risk (0)` or `Bad Credit Risk (1)`.
3. **CIBIL-Style Credit Score (300–900):** Computed as `int(round(900 − P(Bad Risk) × 600))`, clamped to `[300, 900]`, where **higher = lower estimated risk**. The model's 50% classification threshold corresponds to a score of 600.
4. **Transparent Risk Bands:**
   * 🟢 **Low Risk (Prime):** `750 – 900`
   * 🟠 **Medium Risk (Near-Prime):** `650 – 749`
   * 🔴 **High Risk (Sub-Prime):** `300 – 649`
5. **Multiple ML Model Comparison:** Compare **Logistic Regression**, **Random Forest**, and **Decision Tree** on both unseen test metrics and the current applicant in real time.
6. **Prediction Explainability (XAI):** Local **SHAP** bar charts highlighting features pushing estimated risk up (red) or down (green) for each applicant.
7. **Loan Risk Assessment Report:** Displays score, risk tier, decision rule, model used, and top-8 SHAP drivers.
8. **Analytics Dashboard:** Visualizes dataset class distribution, test-set performance, and logged application risk trends.
9. **Prediction History (SQLite):** Persists timestamps, applicant inputs, predicted labels, credit scores, risk bands, and models used in `database/predictions.db`. Databases from before the India localization (0–100 scores, DM inputs) are moved to a `prediction_history_legacy_dm` table, not deleted.
10. **One-Click PDF Export (ReportLab):** Downloads a formatted applicant-level credit risk report (`.pdf`) containing the prediction summary, SHAP factors, submitted inputs, and disclaimers.

---

## 📊 Model Evaluation Results (Unseen Test Set, n = 200)

Evaluated on a stratified holdout test set (`140` Good Risk, `60` Bad Risk):

| Model | Accuracy | Precision (Bad) | Recall (Bad) | F1-Score | ROC-AUC | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Selected Default)** | **0.7500** | **0.5581** | **0.8000** | **0.6575** | **0.8085** | 102 | 38 | **12** | **48** |
| **Random Forest** | 0.7150 | 0.5195 | 0.6667 | 0.5839 | 0.7892 | 103 | 37 | 20 | 40 |
| **Decision Tree** | 0.5850 | 0.3945 | 0.7167 | 0.5089 | 0.6365 | 74 | 66 | 17 | 43 |

**Why Logistic Regression Was Selected as Default:**
* Outperformed both tree-based models across **every evaluation metric** on unseen test data (`0.8085` ROC-AUC, `0.6575` F1-Score).
* Minimized costly **False Negatives** (missed Bad Risk applicants), catching **48 out of 60** risky profiles (only 12 missed) compared to 20 missed by Random Forest.

*Metrics are recomputed from the saved models by `python -m src.training`. The Random Forest row was previously listed as 0.7954 ROC-AUC, which did not match the committed model; the figures above are the committed model's actual results.*
* Generalized better on the small 800-row training set with 61 one-hot encoded features, resisting the overfitting observed in deeper tree ensembles.

---

## 🛠️ Tech Stack

* **Machine Learning & Data:** Python, Scikit-learn, Pandas, NumPy, Joblib
* **Explainable AI (XAI):** SHAP (`LinearExplainer`, `TreeExplainer`)
* **Web Application & Visualisation:** Streamlit, Matplotlib, Seaborn
* **Persistence & Reporting:** SQLite3, ReportLab (PDF generation)
* **Deployment:** Streamlit Community Cloud

---

## 📂 Project Structure

```text
CrediScoreAI/
├── app/
│   ├── streamlit_app.py        # Entry point: page setup & six-page navigation
│   └── ui/
│       ├── content.py          # Plain-language labels, tooltips & SHAP translations
│       ├── samples.py          # Fictional sample applicants
│       ├── state.py            # Wizard state & single assessment entry point
│       ├── resources.py        # Cached models, explainers, data & database
│       ├── theme.py            # Dark fintech theme, gauge & card components
│       └── pages/              # home, assessment, analysis, models, history, insights
├── assets/
│   └── visualisations/         # Saved EDA, Confusion Matrix, ROC, and SHAP plots
├── database/
│   └── predictions.db          # Auto-created SQLite database for prediction history
├── dataset/
│   ├── raw/                    # Original UCI German Credit files (DM, kept for provenance)
│   └── processed/              # Localized (INR) stratified X_train/X_test/y_train/y_test CSVs
├── models/
│   └── saved_models/           # Trained .joblib pipelines & feature_schema.json
├── notebooks/                  # Phase 1–6 Colab development & evaluation notebooks
├── reports/
│   ├── evaluation/             # Saved test_evaluation_metrics.json
│   └── applicant_reports/      # Exported sample PDF reports
├── src/
│   ├── preprocessing.py        # Leak-free ColumnTransformer builder
│   ├── localization.py         # DM → ₹ and Indian banking label mapping
│   ├── training.py             # Model configs, refit, schema & evaluation
│   ├── risk_scoring.py         # 300–900 CIBIL-style score & risk bands
│   ├── prediction.py           # Unified prediction engine & schema validation
│   ├── explainability.py       # Global feature importance & local SHAP explainer
│   ├── database.py             # SQLite prediction history manager
│   └── pdf_report.py           # ReportLab PDF assessment generator
├── scripts/
│   └── regenerate_visualisations.py  # Rebuilds the charts in assets/visualisations
├── tests/
│   ├── test_crediscore.py      # Automated 8-point end-to-end verification suite
│   └── test_ui_layer.py        # UI layer checks + headless Streamlit end-to-end flow
├── .streamlit/config.toml      # App theme
├── requirements.txt
└── README.md

---

## ✅ Running the Tests

```bash
python tests/test_crediscore.py
```

```bash
python tests/test_ui_layer.py
```
