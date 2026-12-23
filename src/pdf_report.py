"""
CrediScore AI — Phase 7: PDF Loan Risk Assessment Report Generator (Feature 10)
Uses ReportLab to export an applicant-level credit risk assessment report as PDF.
"""

from io import BytesIO
from datetime import datetime
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle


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
    readable description column and a short "How to read this report" section is added.
    When omitted, the report is identical to the original layout.
    """
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom", parent=styles["Title"], fontSize=18, textColor=colors.HexColor("#1f2937")
    )
    h2_style = ParagraphStyle(
        "H2Custom", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#1d4ed8"), spaceBefore=10
    )
    note_style = ParagraphStyle(
        "NoteCustom", parent=styles["Normal"], fontSize=8.5, textColor=colors.HexColor("#4b5563")
    )

    story = []
    story.append(Paragraph("CrediScore AI — Loan Risk Assessment Report", title_style))
    story.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Educational ML Prototype",
            note_style,
        )
    )
    story.append(Spacer(1, 12))

    # Section 1: Risk Assessment Summary
    story.append(Paragraph("1. Prediction & Risk Score Summary", h2_style))
    summary_data = [
        ["Metric", "Value"],
        ["Model Used", prediction_result["model_used"]],
        ["Predicted Classification", prediction_result["predicted_label"]],
        ["Prototype Risk Score (0–100)", f"{prediction_result['risk_score']} / 100 (Higher = Higher Risk)"],
        ["Risk Category", f"{prediction_result['risk_category']} ({prediction_result['threshold_rule']})"],
        ["Model Bad-Risk Probability", f"{prediction_result['bad_risk_probability']:.4f} (Uncalibrated)"],
    ]
    summary_table = Table(summary_data, colWidths=[2.3 * inch, 4.4 * inch])
    summary_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
            ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f9fafb")),
            ("PADDING", (0, 0), (-1, -1), 6),
        ])
    )
    story.append(summary_table)
    story.append(Spacer(1, 8))
    story.append(Paragraph(f"<b>Interpretation:</b> {prediction_result['interpretation']}", styles["Normal"]))

    # Section 2: Top SHAP Factors
    story.append(Paragraph("2. Key Factors Influencing This Prediction (SHAP)", h2_style))
    cell_style = ParagraphStyle("Cell", parent=styles["Normal"], fontSize=8.5, leading=10.5)
    top_factors = explanation_result.get("top_factors", [])[:8]
    if plain_factors:
        shap_rows = [["What it means", "Model feature", "SHAP Impact", "Effect on Risk"]]
        for item, plain in zip(top_factors, plain_factors):
            sign = "+" if item["shap_value"] >= 0 else ""
            shap_rows.append([
                Paragraph(escape(str(plain["title"])), cell_style),
                Paragraph(escape(str(item["feature"])), cell_style),
                f"{sign}{item['shap_value']:.4f}",
                item["direction"],
            ])
        col_widths = [2.3 * inch, 2.1 * inch, 1.0 * inch, 1.3 * inch]
    else:
        shap_rows = [["Feature", "SHAP Impact", "Effect on Risk"]]
        for item in top_factors:
            sign = "+" if item["shap_value"] >= 0 else ""
            shap_rows.append([
                str(item["feature"]),
                f"{sign}{item['shap_value']:.4f}",
                item["direction"],
            ])
        col_widths = [3.7 * inch, 1.3 * inch, 1.7 * inch]
    shap_table = Table(shap_rows, colWidths=col_widths)
    shap_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d4ed8")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
            ("PADDING", (0, 0), (-1, -1), 5),
            ("FONTSIZE", (0, 1), (-1, -1), 8.5),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ])
    )
    story.append(shap_table)
    if plain_factors:
        story.append(Spacer(1, 6))
        story.append(Paragraph(
            "<b>How to read this report:</b> The risk score runs from 0 to 100; higher means the "
            "model estimates more risk. Low Risk is below 35, Medium Risk is 35 to below 65, and "
            "High Risk is 65 or above (prototype thresholds). Positive SHAP impacts pushed this "
            "model's risk estimate up and negative impacts pushed it down, compared with an "
            "average applicant in the training data.",
            note_style,
        ))

    # Section 3: Applicant Input Summary
    story.append(Paragraph("3. Applicant Input Summary", h2_style))
    input_rows = [["Feature", "Submitted Value"]]
    for k, v in applicant_inputs.items():
        input_rows.append([k.replace("_", " ").title(), str(v)])
    input_table = Table(input_rows, colWidths=[2.5 * inch, 4.2 * inch])
    input_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#374151")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e5e7eb")),
            ("PADDING", (0, 0), (-1, -1), 4),
            ("FONTSIZE", (0, 1), (-1, -1), 8.5),
        ])
    )
    story.append(input_table)
    story.append(Spacer(1, 12))

    # Disclaimer
    story.append(Paragraph(f"<b>Disclaimer:</b> {prediction_result['disclaimer']}", note_style))
    story.append(Spacer(1, 4))
    story.append(Paragraph(f"<b>Explainability Limitation:</b> {explanation_result['limitation_note']}", note_style))

    doc.build(story)
    return buffer.getvalue()
