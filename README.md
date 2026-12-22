# CrediScore AI — Credit Risk Classification & Explainability Prototype

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://crediscore-ai.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

**Live Application:** https://crediscore-ai.streamlit.app/


**CrediScore AI** is an educational Machine Learning prototype developed for the **CodeAlpha Machine Learning Internship (Task 1 — Credit Scoring Model)**. It evaluates applicant profiles using multiple classification models, outputs an interpretable **0-100 Prototype Risk Score**, explains predictions with **SHAP**, logs predictions in **SQLite**, and exports applicant-level **PDF Risk Assessment Reports** via **Streamlit**.

> **Disclaimer:** This is an educational ML prototype trained on historical public data (UCI Statlog German Credit Dataset, 1994). It is **not** a real-world credit score and must **not** be used for automated lending decisions.

## Key Features (All 10 Implemented)
1. **Applicant Information Form** — Structured Streamlit form aligned with all 20 dataset features.
2. **Credit Risk Prediction** — Classifies applicants into `Good Credit Risk (0)` or `Bad Credit Risk (1)`.
3. **Prototype Risk Score (0-100)** — Lower = lower estimated risk; higher = higher estimated risk (from uncalibrated model probabilities).
4. **Risk Category Classification** — Documented thresholds: Low (`< 35.0`), Medium (`35.0 - 64.9`), High (`>= 65.0`).
5. **Multiple ML Model Comparison** — Logistic Regression, Random Forest, and Decision Tree.
6. **Prediction Explainability (XAI)** — Global feature importance and local SHAP explanations.
7. **Loan Risk Assessment Report** — Applicant summary, risk score, category, model used, and top SHAP factors.
8. **Analytics Dashboard** — Dataset statistics, target balance, model metrics, and prediction stats.
9. **Prediction History (SQLite)** — Stores timestamps, inputs, risk scores, categories, and models used.
10. **PDF Export (ReportLab)** — Downloadable applicant-level credit risk assessment report.

## Model Evaluation Results (Unseen Test Set, n = 200)
| Model | Accuracy | Precision (Bad) | Recall (Bad) | F1-Score | ROC-AUC | FN | FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Default)** | **0.7500** | **0.5581** | **0.8000** | **0.6575** | **0.8085** | **12** | **38** |
| **Random Forest** | 0.7400 | 0.5541 | 0.6833 | 0.6119 | 0.7954 | 19 | 33 |
| **Decision Tree** | 0.5850 | 0.3945 | 0.7167 | 0.5089 | 0.6365 | 17 | 66 |

**Model Selection:** Logistic Regression outperformed both tree models across every metric on unseen data, catching 48/60 Bad Risk applicants (only 12 False Negatives) with lower overfitting.

## Documented Limitations
- **Small Historical Dataset:** 1,000 records from 1994 Germany (Deutsche Marks, DM).
- **Uncalibrated Probabilities:** `class_weight='balanced'` shifts raw probabilities upward; they are not calibrated default rates.
- **Fairness & Selection Bias:** SHAP exposes demographic attributes (`personal_status`, `foreign_worker`, `age_years`) and historical selection bias; explanations do not prove fairness or causation.

## Quickstart
```bash
pip install -r requirements.txt
python tests/test_crediscore.py
streamlit run app/streamlit_app.py
```