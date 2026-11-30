import os
from datetime import datetime
from typing import Any, Dict

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas


def ensure_export_dir() -> str:
    export_dir = os.path.join(os.getcwd(), "exports")
    os.makedirs(export_dir, exist_ok=True)
    return export_dir


def _short_code(prefix: str, raw_value: str) -> str:
    return f"{prefix}-{str(raw_value)[:6].upper()}"


def _format_datetime(value: Any) -> str:
    if isinstance(value, datetime):
        return value.strftime("%d %b %Y, %I:%M %p")
    if value:
        return str(value)
    return "-"


def _pretty_label(label: str) -> str:
    return (
        label.replace("SleepHours", "Sleep Hours")
        .replace("ActivityLevel", "Activity Level")
        .replace("FamilyHistory", "Family History")
        .replace("HighBP", "High BP")
        .replace("HeartDisease", "Heart Condition")
        .replace("StressLevel", "Stress Level")
        .replace("OxygenLevel", "Oxygen Level")
    )


def _risk_colors(risk: str):
    palette = {
        "High": (colors.HexColor("#b42318"), colors.HexColor("#fde7e4")),
        "Medium": (colors.HexColor("#b54708"), colors.HexColor("#fef0c7")),
        "Low": (colors.HexColor("#067647"), colors.HexColor("#dcfae6")),
    }
    return palette.get(risk or "Low", palette["Low"])


def _draw_medical_badge(c: canvas.Canvas, x: float, y: float) -> None:
    c.saveState()
    c.setFillColor(colors.HexColor("#e0f2fe"))
    c.circle(x, y, 14 * mm, fill=1, stroke=0)
    c.setFillColor(colors.HexColor("#0284c7"))
    c.rect(x - 2 * mm, y - 8 * mm, 4 * mm, 16 * mm, fill=1, stroke=0)
    c.rect(x - 8 * mm, y - 2 * mm, 16 * mm, 4 * mm, fill=1, stroke=0)
    c.setStrokeColor(colors.HexColor("#0f172a"))
    c.setLineWidth(1.5)
    c.line(x - 17 * mm, y - 11 * mm, x - 9 * mm, y - 3 * mm)
    c.line(x - 9 * mm, y - 3 * mm, x - 2 * mm, y - 8 * mm)
    c.line(x - 2 * mm, y - 8 * mm, x + 5 * mm, y + 6 * mm)
    c.line(x + 5 * mm, y + 6 * mm, x + 15 * mm, y - 1 * mm)
    c.restoreState()


def generate_report_pdf(test_doc: Dict[str, Any], user: Dict[str, Any]) -> str:
    export_dir = ensure_export_dir()
    filename = f"CardioClue_Report_{test_doc['testId']}.pdf"
    path = os.path.join(export_dir, filename)

    c = canvas.Canvas(path, pagesize=A4)
    width, height = A4
    margin = 16 * mm
    accent_color, soft_color = _risk_colors(test_doc.get("riskResult"))
    report_time = (
        test_doc.get("submittedAtDisplay")
        or test_doc.get("report", {}).get("submittedAtDisplay")
        or test_doc.get("submittedAt")
        or test_doc.get("timestamp")
        or test_doc.get("report", {}).get("generatedAt")
    )

    c.setFillColor(colors.HexColor("#f8fbff"))
    c.rect(0, 0, width, height, fill=1, stroke=0)

    c.setFillColor(colors.HexColor("#0f4c81"))
    c.roundRect(margin, height - 58 * mm, width - 2 * margin, 42 * mm, 8 * mm, fill=1, stroke=0)
    _draw_medical_badge(c, margin + 22 * mm, height - 37 * mm)

    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(margin + 42 * mm, height - 27 * mm, "CardioClue Clinical Report")
    c.setFont("Helvetica", 10)
    c.drawString(margin + 42 * mm, height - 34 * mm, "AI-assisted cardiovascular wellness summary")
    c.drawString(margin + 42 * mm, height - 40 * mm, "Prepared for review and follow-up guidance")

    c.setFillColor(soft_color)
    c.roundRect(width - 68 * mm, height - 47 * mm, 46 * mm, 20 * mm, 5 * mm, fill=1, stroke=0)
    c.setFillColor(accent_color)
    c.setFont("Helvetica-Bold", 14)
    c.drawCentredString(width - 45 * mm, height - 35 * mm, f"{test_doc.get('riskResult', '-') } Risk")
    c.setFont("Helvetica", 8)
    c.drawCentredString(width - 45 * mm, height - 40 * mm, "Current assessment")

    top_cards_y = height - 72 * mm
    card_width = (width - 2 * margin - 8 * mm) / 2

    c.setFillColor(colors.white)
    c.setStrokeColor(colors.HexColor("#d0dbe7"))
    c.roundRect(margin, top_cards_y - 27 * mm, card_width, 27 * mm, 4 * mm, fill=1, stroke=1)
    c.roundRect(margin + card_width + 8 * mm, top_cards_y - 27 * mm, card_width, 27 * mm, 4 * mm, fill=1, stroke=1)

    c.setFillColor(colors.HexColor("#475467"))
    c.setFont("Helvetica-Bold", 10)
    c.drawString(margin + 6 * mm, top_cards_y - 8 * mm, "Patient Snapshot")
    c.drawString(margin + card_width + 14 * mm, top_cards_y - 8 * mm, "Report Snapshot")

    c.setFillColor(colors.HexColor("#101828"))
    c.setFont("Helvetica", 10)
    c.drawString(margin + 6 * mm, top_cards_y - 15 * mm, f"Name: {user.get('name', '-')}")
    c.drawString(margin + 6 * mm, top_cards_y - 21 * mm, f"Age/Gender: {user.get('age', '-')} / {user.get('gender', '-')}")
    c.drawString(margin + 6 * mm, top_cards_y - 27 * mm, f"Patient ID: {_short_code('USR', user.get('userId', '------'))}")

    c.drawString(margin + card_width + 14 * mm, top_cards_y - 15 * mm, f"Report ID: {_short_code('RPT', test_doc.get('testId', '------'))}")
    c.drawString(margin + card_width + 14 * mm, top_cards_y - 21 * mm, f"Generated: {_format_datetime(report_time)}")
    confidence = test_doc.get("mlConfidence")
    confidence_text = f"{confidence * 100:.1f}%" if isinstance(confidence, (float, int)) and confidence else "N/A"
    c.drawString(margin + card_width + 14 * mm, top_cards_y - 27 * mm, f"AI Confidence: {confidence_text}")

    summary_y = top_cards_y - 39 * mm
    c.setFillColor(colors.white)
    c.roundRect(margin, summary_y - 24 * mm, width - 2 * margin, 24 * mm, 4 * mm, fill=1, stroke=0)
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica-Bold", 11)
    c.drawString(margin + 6 * mm, summary_y - 8 * mm, "Clinical Summary")
    c.setFont("Helvetica", 9.5)
    summary_text = (
        f"The current report indicates a {test_doc.get('riskResult', '-').lower()} cardiovascular risk profile. "
        "Review the submitted lifestyle and health indicators below and use the report as a supportive screening aid."
    )
    text_obj = c.beginText(margin + 6 * mm, summary_y - 15 * mm)
    text_obj.textLines(summary_text)
    c.drawText(text_obj)

    response_top = summary_y - 34 * mm
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica-Bold", 11)
    c.drawString(margin, response_top, "Submitted Responses")

    responses = list(test_doc.get("responses", {}).items())
    row_y = response_top - 8 * mm
    col_gap = 10 * mm
    col_width = (width - 2 * margin - col_gap) / 2

    for index, (key, value) in enumerate(responses):
        col = index % 2
        if index and col == 0:
            row_y -= 13 * mm
        if row_y < 26 * mm:
            c.showPage()
            c.setFillColor(colors.HexColor("#f8fbff"))
            c.rect(0, 0, width, height, fill=1, stroke=0)
            row_y = height - 24 * mm
        x = margin + (col_width + col_gap) * col
        c.setFillColor(colors.white)
        c.setStrokeColor(colors.HexColor("#d0dbe7"))
        c.roundRect(x, row_y - 10 * mm, col_width, 10 * mm, 3 * mm, fill=1, stroke=1)
        c.setFillColor(colors.HexColor("#475467"))
        c.setFont("Helvetica-Bold", 8.5)
        c.drawString(x + 4 * mm, row_y - 4 * mm, _pretty_label(key))
        c.setFillColor(colors.HexColor("#101828"))
        c.setFont("Helvetica", 8.5)
        c.drawRightString(x + col_width - 4 * mm, row_y - 4 * mm, str(value))

    footer_y = 12 * mm
    c.setStrokeColor(colors.HexColor("#bfd6ea"))
    c.line(margin, footer_y + 4 * mm, width - margin, footer_y + 4 * mm)
    c.setFillColor(colors.HexColor("#667085"))
    c.setFont("Helvetica", 8)
    c.drawString(margin, footer_y, "CardioClue report - For academic project use and screening support")
    c.drawRightString(width - margin, footer_y, _format_datetime(report_time))

    c.save()
    return path
