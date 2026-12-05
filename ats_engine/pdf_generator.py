import os
import re
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    HRFlowable,
    ListFlowable,
    ListItem,
)


def _convert_inline_markdown(text: str) -> str:
    """Convert common inline markdown (bold, italic, links) to ReportLab XML tags."""
    # Escape raw ampersands that aren't part of an XML entity
    text = re.sub(r'&(?!(?:amp|lt|gt|quot|apos);)', '&amp;', text)
    
    # Bold: **text** or __text__ -> <b>text</b>
    text = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'__(.*?)__', r'<b>\1</b>', text)
    
    # Italic: *text* or _text_ -> <i>text</i>
    text = re.sub(r'(?<!\*)\*(?!\*)(.*?)(?<!\*)\*(?!\*)', r'<i>\1</i>', text)
    text = re.sub(r'(?<!_)_(?!_)(.*?)(?<!_)_(?!_)', r'<i>\1</i>', text)
    
    # Links: [text](url) -> <a href="url" color="#0055aa"><u>text</u></a>
    text = re.sub(r'\[(.*?)\]\((https?://[^\s)]+)\)', r'<a href="\2" color="#0055aa"><u>\1</u></a>', text)
    
    # Strip backticks
    text = re.sub(r'`(.*?)`', r'<b>\1</b>', text)
    
    return text.strip()


def markdown_to_ats_pdf(markdown_text: str, output_path: str = "ats_corrected_resume.pdf") -> str:
    """
    Generate an ATS-compliant, single-column, cleanly styled PDF from markdown text.
    Uses standard fonts, clear headings, consistent spacing, and searchable text layers.
    """
    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    
    # ATS-friendly margins: 0.5 inches (36 pt)
    doc = SimpleDocTemplate(
        str(out_file),
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )
    
    styles = getSampleStyleSheet()
    
    # Typography tailored for ATS parsing & executive readability
    name_style = ParagraphStyle(
        'ATSName',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        alignment=1,  # Center
        textColor=colors.HexColor('#111827'),
        spaceAfter=3,
    )
    
    contact_style = ParagraphStyle(
        'ATSContact',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=12,
        alignment=1,  # Center
        textColor=colors.HexColor('#4B5563'),
        spaceAfter=10,
    )
    
    heading_style = ParagraphStyle(
        'ATSHeading',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor('#0F172A'),
        spaceBefore=8,
        spaceAfter=2,
        keepWithNext=True,
    )
    
    subheading_style = ParagraphStyle(
        'ATSSubHeading',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=13,
        textColor=colors.HexColor('#1E293B'),
        spaceBefore=4,
        spaceAfter=2,
        keepWithNext=True,
    )
    
    body_style = ParagraphStyle(
        'ATSBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor('#334155'),
        spaceAfter=3,
    )
    
    bullet_style = ParagraphStyle(
        'ATSBullet',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor('#334155'),
        leftIndent=14,
        firstLineIndent=-10,
        spaceAfter=2.5,
    )
    
    story = []
    lines = markdown_text.splitlines()
    i = 0
    total_lines = len(lines)
    is_first_header = True
    
    while i < total_lines:
        line = lines[i].strip()
        if not line:
            i += 1
            continue
            
        # 1. Candidate Name (# Name)
        if line.startswith("# ") and is_first_header:
            name_text = _convert_inline_markdown(line[2:].strip())
            story.append(Paragraph(name_text, name_style))
            is_first_header = False
            i += 1
            # Check if next lines are contact details
            contact_parts = []
            while i < total_lines and not lines[i].strip().startswith("#"):
                sub = lines[i].strip()
                if sub:
                    contact_parts.append(sub)
                i += 1
            if contact_parts:
                contact_text = _convert_inline_markdown(" | ".join(contact_parts))
                story.append(Paragraph(contact_text, contact_style))
                story.append(Spacer(1, 4))
            continue
            
        # 2. Main Section Headers (## Section)
        elif line.startswith("## "):
            sec_title = _convert_inline_markdown(line[3:].strip().upper())
            story.append(Spacer(1, 4))
            story.append(Paragraph(sec_title, heading_style))
            # Subtle horizontal rule under section headers
            story.append(HRFlowable(
                width="100%",
                thickness=0.8,
                color=colors.HexColor('#CBD5E1'),
                spaceBefore=1,
                spaceAfter=5
            ))
            i += 1
            continue
            
        # 3. Subheadings (### Subheading)
        elif line.startswith("### "):
            sub_text = _convert_inline_markdown(line[4:].strip())
            story.append(Paragraph(sub_text, subheading_style))
            i += 1
            continue
            
        # 4. Bullet Points (- or * or •)
        elif line.startswith(("- ", "* ", "• ")):
            bullet_text = _convert_inline_markdown(line[2:].strip())
            # Use standard bullet character
            formatted_bullet = f"&bull;  {bullet_text}"
            story.append(Paragraph(formatted_bullet, bullet_style))
            i += 1
            continue
            
        # 5. Normal paragraphs or role headers (e.g. **Title** | Company)
        else:
            para_text = _convert_inline_markdown(line)
            story.append(Paragraph(para_text, body_style))
            i += 1
            
    doc.build(story)
    return str(out_file)
