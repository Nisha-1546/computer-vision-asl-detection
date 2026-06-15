from __future__ import annotations

from pathlib import Path

from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)


ROOT = Path(__file__).resolve().parent
MARKDOWN_PATH = ROOT / "PROJECT_REPORT.md"
PDF_PATH = ROOT / "PROJECT_REPORT.pdf"


def build_story() -> list:
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCenter",
        parent=styles["Title"],
        alignment=TA_CENTER,
        spaceAfter=18,
    )
    heading_style = ParagraphStyle(
        "Heading",
        parent=styles["Heading2"],
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        leading=15,
        spaceAfter=6,
    )
    small_center = ParagraphStyle(
        "SmallCenter",
        parent=styles["BodyText"],
        alignment=TA_CENTER,
        spaceAfter=6,
    )

    story: list = []
    lines = MARKDOWN_PATH.read_text(encoding="utf-8").splitlines()

    story.append(Spacer(1, 0.4 * inch))
    story.append(Paragraph("Project Report", title_style))
    story.append(Paragraph("SignSpeak: Real-Time American Sign Language to Text Translator", title_style))
    story.append(Spacer(1, 0.1 * inch))

    in_team_section = False
    team_items = []
    current_bullets = []

    def flush_bullets():
        nonlocal current_bullets
        if current_bullets:
            flow = ListFlowable(
                [ListItem(Paragraph(item, body_style)) for item in current_bullets],
                bulletType="bullet",
                leftIndent=18,
            )
            story.append(flow)
            story.append(Spacer(1, 0.05 * inch))
            current_bullets = []

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            flush_bullets()
            continue
        if line.startswith("# "):
            flush_bullets()
            continue
        if line.startswith("## Team Details"):
            in_team_section = True
            story.append(Paragraph("Team Details", heading_style))
            continue
        if line.startswith("## "):
            flush_bullets()
            story.append(Paragraph(line[3:], heading_style))
            in_team_section = False
            continue
        if line.startswith("### "):
            flush_bullets()
            story.append(Paragraph(line[4:], styles["Heading3"]))
            continue
        if line.startswith("1.") or line.startswith("2.") or line.startswith("3.") or line.startswith("4.") or line.startswith("5.") or line.startswith("6.") or line.startswith("7.") or line.startswith("8.") or line.startswith("9."):
            flush_bullets()
            story.append(Paragraph(line, body_style))
            continue
        if line.startswith("- "):
            current_bullets.append(line[2:])
            continue
        if line.startswith("**") and line.endswith("**") and "Title" in line:
            story.append(Paragraph(line.strip("*"), small_center))
            continue

        if in_team_section:
            team_items.append(line)
            continue

        story.append(Paragraph(line, body_style))

    flush_bullets()
    return story


def main() -> None:
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        rightMargin=50,
        leftMargin=50,
        topMargin=50,
        bottomMargin=50,
    )
    story = build_story()
    doc.build(story)
    print(f"Saved {PDF_PATH}")


if __name__ == "__main__":
    main()
