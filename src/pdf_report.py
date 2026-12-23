"""
CrediScore AI — Phase 7: PDF Loan Risk Assessment Report Generator (Feature 10)
Uses ReportLab to export an applicant-level credit risk assessment report as PDF,
with ₹ amounts, the 300–900 CIBIL-style credit score and Indian banking labels.

ReportLab's built-in Helvetica has no ₹ or ≥ glyphs, so the report embeds DejaVu Sans,
which ships with matplotlib (already a project dependency).
"""

import os
from io import BytesIO
from datetime import datetime
from xml.sax.saxutils import escape

import matplotlib
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

from src.localization import format_inr
from src.risk_scoring import SCORE_MIN, SCORE_MAX, NEAR_PRIME_MIN, PRIME_MIN

FONT = "DejaVuSans"
FONT_BOLD = "DejaVuSans-Bold"

# Readable labels for the applicant input table (Indian banking terms).
INPUT_LABELS = {
    "credit_amount": "Loan Amount (₹ INR)",
    "duration_months": "Loan Tenure (Months)",
    "installment_rate_pct": "EMI-to-Income Burden / FOIR Tier (1–4)",
    "purpose": "Loan Purpose",
    "credit_history": "Repayment Track Record",
    "checking_status": "Salary / Bank Account Balance",
    "savings_status": "Savings / FD Balance",
    "existing_credits": "Existing Loans at This Bank",
    "other_debtors": "Co-applicant / Guarantor",
    "other_installment_plans": "Other EMIs / Installment Loans",
    "employment_since": "Time in Current Job",
    "job": "Job Type",
    "age_years": "Age (Years)",
    "housing": "Housing",
    "residence_since": "Time at Current Address (1–4)",
    "property_magnitude": "Most Valuable Asset",
    "num_dependents": "People Financially Supported",
    "personal_status": "Personal Status (Dataset Category)",
    "own_telephone": "Registered Phone",
    "residency_status": "Residency Status (Dataset Category)",
}


def _register_fonts() -> None:
    if FONT in pdfmetrics.getRegisteredFontNames():
        return
    font_dir = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    pdfmetrics.registerFont(TTFont(FONT, os.path.join(font_dir, "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont(FONT_BOLD, os.path.join(font_dir, "DejaVuSans-Bold.ttf")))
    addMapping(FONT, 0, 0, FONT)
    addMapping(FONT, 1, 0, FONT_BOLD)


def _format_input(key: str, value) -> str:
    if value is None or value == "":
        return "Not provided"
    if key == "credit_amount":
        return format_inr(value)
    return str(value)


def generate_assessment_pdf(
    applicant_inputs: dict,
    prediction_result: dict,
    explanation_result: dict,
    plain_factors: list | None = None,
) -> bytes:
    """
    Generates a structured PDF credit risk assessment report and returns raw PDF bytes.

    plain_factors (optional): plain-language versions of explanation_result["top_factors"],
    in the same order, each a dict with a "title" key. When given, the SHAP table gains a
    readable description column.
    """
    _register_fonts()
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="CrediScore AI — Loan Risk Assessment Report",
    )

    styles = getSampleStyleSheet()
    body = ParagraphStyle("BodyIN", parent=styles["Normal"], fontName=FONT, fontSize=9.5, leading=12.5)
    title_style = ParagraphStyle(
        "TitleCustom", parent=styles["Title"], fontName=FONT_BOLD, fontSize=17, textColor=colors.HexColor("#1f2937")
    )
    h2_style = ParagraphStyle(
        "H2Custom", parent=styles["Heading2"], fontName=FONT_BOLD, fontSize=12,
        textColor=colors.HexColor("#1d4ed8"), spaceBefore=10,
    )
    note_style = ParagraphStyle(
        "NoteCustom", parent=styles["Normal"], fontName=FONT, fontSize=8, leading=10.5,
        textColor=colors.HexColor("#4b5563"),
    )
    cell_style = ParagraphStyle("Cell", parent=styles["Normal"], fontName=FONT, fontSize=8.5, leading=10.5)

    def cell(text) -> Paragraph:
        return Paragraph(escape(str(text)), cell_style)

    def table_style(header_color: str, grid: str = "#d1d5db") -> TableStyle:
        return TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), FONT_BOLD),
            ("FONTNAME", (0, 1), (-1, -1), FONT),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor(grid)),
            ("PADDING", (0, 0), (-1, -1), 5),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ])

    story = []
    story.append(Paragraph("CrediScore AI — Loan Risk Assessment Report", title_style))
    story.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%d %b %Y, %H:%M')} | Educational ML Prototype | India (INR) edition",
            note_style,
        )
    )
    story.append(Spacer(1, 12))

    # Section 1: Credit Score Summary
    story.append(Paragraph("1. Prediction & Credit Score Summary", h2_style))
    summary_data = [
        ["Metric", "Value"],
        ["Model Used", prediction_result["model_used"]],
        ["Predicted Classification", prediction_result["predicted_label"]],
        [f"CIBIL-Style Credit Score ({SCORE_MIN}–{SCORE_MAX})",
         f"{prediction_result['credit_score']} / {SCORE_MAX} (Higher = Lower Risk)"],
        ["Risk Band", cell(f"{prediction_result['risk_category']} ({prediction_result['threshold_rule']})")],
        ["Model Bad-Risk Probability", f"{prediction_result['bad_risk_probability']:.4f} (Uncalibrated)"],
    ]
    summary_table = Table(summary_data, colWidths=[2.5 * inch, 4.2 * inch])
    summary_style = table_style("#1f2937")
    summary_style.add("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f9fafb"))
    summary_table.setStyle(summary_style)
    story.append(summary_table)
    story.append(Spacer(1, 8))
    story.append(Paragraph(f"<b>Interpretation:</b> {escape(prediction_result['interpretation'])}", body))

    # Section 2: Top SHAP Factors
    story.append(Paragraph("2. Key Factors Influencing This Prediction (SHAP)", h2_style))
    top_factors = explanation_result.get("top_factors", [])[:8]
    if plain_factors:
        shap_rows = [["What it means", "Model feature", "SHAP Impact", "Effect on Risk"]]
        for item, plain in zip(top_factors, plain_factors):
            sign = "+" if item["shap_value"] >= 0 else ""
            shap_rows.append([
                cell(plain["title"]), cell(item["feature"]), f"{sign}{item['shap_value']:.4f}", item["direction"],
            ])
        col_widths = [2.3 * inch, 2.1 * inch, 1.0 * inch, 1.3 * inch]
    else:
        shap_rows = [["Feature", "SHAP Impact", "Effect on Risk"]]
        for item in top_factors:
            sign = "+" if item["shap_value"] >= 0 else ""
            shap_rows.append([cell(item["feature"]), f"{sign}{item['shap_value']:.4f}", item["direction"]])
        col_widths = [3.7 * inch, 1.3 * inch, 1.7 * inch]
    shap_table = Table(shap_rows, colWidths=col_widths)
    shap_table.setStyle(table_style("#1d4ed8"))
    story.append(shap_table)
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        f"<b>How to read this report:</b> The credit score runs from {SCORE_MIN} to {SCORE_MAX}; like a "
        f"CIBIL score, higher means the model estimates lower risk. Prime (Low Risk) is {PRIME_MIN}–{SCORE_MAX}, "
        f"Near-Prime (Medium Risk) is {NEAR_PRIME_MIN}–{PRIME_MIN - 1} and Sub-Prime (High Risk) is "
        f"{SCORE_MIN}–{NEAR_PRIME_MIN - 1} (prototype bands). Positive SHAP impacts pushed this model's risk "
        "estimate up (lowering the score) and negative impacts pushed it down, compared with an average "
        "applicant in the training data.",
        note_style,
    ))

    # Section 3: Applicant Input Summary
    story.append(Paragraph("3. Applicant Input Summary", h2_style))
    input_rows = [["Detail", "Submitted Value"]]
    for k, v in applicant_inputs.items():
        input_rows.append([cell(INPUT_LABELS.get(k, k.replace("_", " ").title())), cell(_format_input(k, v))])
    input_table = Table(input_rows, colWidths=[2.7 * inch, 4.0 * inch])
    input_table.setStyle(table_style("#374151", grid="#e5e7eb"))
    story.append(input_table)
    story.append(Spacer(1, 12))

    # Disclaimer
    story.append(Paragraph(f"<b>Disclaimer:</b> {escape(prediction_result['disclaimer'])}", note_style))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        f"<b>Explainability Limitation:</b> {escape(explanation_result['limitation_note'])}", note_style
    ))

    doc.build(story)
    return buffer.getvalue()
