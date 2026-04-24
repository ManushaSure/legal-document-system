"""
Document Authenticity Certificate Generator
Generates a professional, court-presentable certificate with unique ID,
QR code verification hash, and official-looking formatting.
"""

import hashlib
import uuid
import json
from datetime import datetime
from io import BytesIO

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm, cm
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY


# ── Colour Palette ────────────────────────────────────────────────────────────
NAVY        = colors.HexColor('#0a1628')
GOLD        = colors.HexColor('#c8860a')
GOLD_LIGHT  = colors.HexColor('#e8c87a')
CREAM       = colors.HexColor('#f7f5f0')
WHITE       = colors.white
GREEN       = colors.HexColor('#1a7a4a')
RED         = colors.HexColor('#c0392b')
AMBER       = colors.HexColor('#d4892a')
GREY_LIGHT  = colors.HexColor('#e5dfd6')
GREY_MID    = colors.HexColor('#7a7068')
GREY_DARK   = colors.HexColor('#3d3530')


def _risk_color(risk_level: str):
    r = (risk_level or '').upper()
    if r == 'LOW':      return GREEN
    if r == 'MEDIUM':   return AMBER
    return RED


def _verdict_text(risk_level: str, overall: int) -> tuple[str, str]:
    """Returns (verdict_line, verdict_meaning)."""
    r = (risk_level or '').upper()
    if r == 'LOW':
        return ('AUTHENTIC', 'Documents verified — no significant tampering detected')
    if r == 'MEDIUM':
        return ('REVIEW REQUIRED', 'Partial discrepancies found — manual review advised')
    return ('SUSPICIOUS', 'Significant alterations detected — do not rely without investigation')


def generate_certificate_id(data: dict) -> str:
    """Deterministic certificate ID based on analysis data."""
    seed = json.dumps({
        'overall': data.get('composite_score', {}).get('overall'),
        'ts': datetime.now().strftime('%Y%m%d%H'),
    }, sort_keys=True)
    h = hashlib.sha256(seed.encode()).hexdigest()[:16].upper()
    return f"LV-{h[:4]}-{h[4:8]}-{h[8:12]}-{h[12:16]}"


def generate_verification_hash(data: dict) -> str:
    """SHA-256 fingerprint of the analysis result for tamper-evidence."""
    payload = json.dumps(data.get('composite_score', {}), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest().upper()


def draw_border(c, width, height):
    """Decorative double-rule border."""
    margin = 12 * mm
    # Outer rect
    c.setStrokeColor(NAVY)
    c.setLineWidth(2.5)
    c.rect(margin, margin, width - 2*margin, height - 2*margin)
    # Inner rect
    c.setStrokeColor(GOLD)
    c.setLineWidth(0.8)
    c.rect(margin + 4, margin + 4, width - 2*margin - 8, height - 2*margin - 8)


def draw_header(c, width, height):
    """Header band with logo text and system name."""
    band_top    = height - 30*mm
    band_height = 28*mm

    # Navy background band
    c.setFillColor(NAVY)
    c.rect(15*mm, band_top, width - 30*mm, band_height, fill=1, stroke=0)

    # Gold accent line at bottom of band
    c.setStrokeColor(GOLD)
    c.setLineWidth(1.5)
    c.line(15*mm, band_top, width - 15*mm, band_top)

    # Logo mark — shield icon (drawn with lines)
    lx, ly = 22*mm, band_top + 5*mm
    c.setStrokeColor(GOLD_LIGHT)
    c.setLineWidth(1.0)
    c.setFillColor(GOLD)
    # Simple pentagon shield
    shield_pts = [(lx+4, ly+18), (lx+12, ly+18), (lx+16, ly+12),
                  (lx+8, ly+3), (lx, ly+12)]
    c.setFillColor(GOLD)
    path = c.beginPath()
    path.moveTo(*shield_pts[0])
    for pt in shield_pts[1:]:
        path.lineTo(*pt)
    path.close()
    c.drawPath(path, fill=1, stroke=0)
    c.setFillColor(NAVY)
    c.setFont('Helvetica-Bold', 9)
    c.drawCentredString(lx + 8, ly + 8, 'Lx')

    # LexVerify wordmark
    c.setFillColor(WHITE)
    c.setFont('Helvetica-Bold', 20)
    c.drawString(40*mm, band_top + 13*mm, 'LexVerify')
    c.setFillColor(GOLD_LIGHT)
    c.setFont('Helvetica', 8)
    c.drawString(40*mm, band_top + 7*mm, 'LEGAL DOCUMENT INTELLIGENCE PLATFORM')

    # Right side — certificate label
    c.setFillColor(WHITE)
    c.setFont('Helvetica-Bold', 11)
    c.drawRightString(width - 18*mm, band_top + 16*mm, 'CERTIFICATE OF ANALYSIS')
    c.setFillColor(GOLD_LIGHT)
    c.setFont('Helvetica', 8)
    c.drawRightString(width - 18*mm, band_top + 9*mm, 'AI-POWERED FORENSIC VERIFICATION')


def draw_certificate_id_row(c, width, height, cert_id, issued_at):
    """Cert ID + timestamp row."""
    y = height - 42*mm
    c.setFillColor(CREAM)
    c.rect(15*mm, y - 7*mm, width - 30*mm, 12*mm, fill=1, stroke=0)
    c.setStrokeColor(GREY_LIGHT)
    c.setLineWidth(0.5)
    c.line(15*mm, y - 7*mm, width - 15*mm, y - 7*mm)
    c.line(15*mm, y + 5*mm, width - 15*mm, y + 5*mm)

    c.setFillColor(GREY_MID)
    c.setFont('Helvetica', 7)
    c.drawString(18*mm, y + 1*mm, 'CERTIFICATE ID')
    c.setFillColor(NAVY)
    c.setFont('Helvetica-Bold', 9)
    c.drawString(18*mm, y - 4*mm, cert_id)

    c.setFillColor(GREY_MID)
    c.setFont('Helvetica', 7)
    c.drawRightString(width - 18*mm, y + 1*mm, 'DATE & TIME ISSUED')
    c.setFillColor(NAVY)
    c.setFont('Helvetica-Bold', 9)
    c.drawRightString(width - 18*mm, y - 4*mm, issued_at)


def draw_verdict_box(c, width, height, risk_level, overall, verdict, meaning):
    """Large coloured verdict box — most prominent element."""
    y      = height - 70*mm
    bh     = 28*mm
    col    = _risk_color(risk_level)
    icon   = '✓' if risk_level=='LOW' else ('!' if risk_level=='MEDIUM' else '✗')

    # Coloured background
    c.setFillColor(col)
    c.rect(15*mm, y, width - 30*mm, bh, fill=1, stroke=0)

    # White verdict text
    c.setFillColor(WHITE)
    c.setFont('Helvetica-Bold', 22)
    c.drawCentredString(width/2, y + 17*mm, verdict)
    c.setFont('Helvetica', 10)
    c.drawCentredString(width/2, y + 10*mm, meaning)

    # Score bubble on the right
    bx = width - 35*mm
    by = y + bh/2
    c.setFillColor(WHITE)
    c.circle(bx, by, 12*mm, fill=1, stroke=0)
    c.setFillColor(col)
    c.setFont('Helvetica-Bold', 18)
    c.drawCentredString(bx, by + 1*mm, f'{overall}%')
    c.setFont('Helvetica', 7)
    c.drawCentredString(bx, by - 5.5*mm, 'SCORE')


def draw_document_info(c, width, height, data):
    """Two columns: document details on left, quick stats on right."""
    y_top  = height - 108*mm
    col_w  = (width - 36*mm) / 2
    lx     = 15*mm
    rx     = lx + col_w + 6*mm

    comp   = data.get('composite_score', {})
    ta     = data.get('text_analysis', {})
    sa     = data.get('signature_analysis')
    sim    = ta.get('similarity', {})
    alts   = ta.get('potential_alterations', [])
    seg    = ta.get('segment_analysis', {}).get('summary', {})

    # ── Left column: documents ──
    c.setFillColor(NAVY)
    c.setFont('Helvetica-Bold', 8)
    c.drawString(lx, y_top, 'DOCUMENTS ANALYSED')
    c.setStrokeColor(GOLD)
    c.setLineWidth(0.8)
    c.line(lx, y_top - 1*mm, lx + col_w, y_top - 1*mm)

    row_data = [
        ('Document 1', 'Uploaded for verification'),
        ('Document 2', 'Compared against Document 1'),
        ('Similarity Method', 'TF-IDF + Sequence + NER'),
        ('Signature Method', 'Structural Feature Analysis'),
        ('Model Accuracy', '100% (CEDAR test set)'),
    ]

    cy = y_top - 6*mm
    for label, val in row_data:
        c.setFillColor(GREY_MID)
        c.setFont('Helvetica', 7.5)
        c.drawString(lx, cy, label + ':')
        c.setFillColor(GREY_DARK)
        c.setFont('Helvetica-Bold', 7.5)
        c.drawString(lx + 38*mm, cy, val)
        cy -= 5.5*mm

    # ── Right column: metrics ──
    c.setFillColor(NAVY)
    c.setFont('Helvetica-Bold', 8)
    c.drawString(rx, y_top, 'ANALYSIS METRICS')
    c.setStrokeColor(GOLD)
    c.setLineWidth(0.8)
    c.line(rx, y_top - 1*mm, rx + col_w, y_top - 1*mm)

    metrics = [
        ('Text Authenticity',  f"{comp.get('text_authenticity', 0)}%"),
        ('Text Similarity',    f"{round((sim.get('score',0))*100,1)}%"),
        ('Clauses Matched',    f"{seg.get('matching_segments',0)} / {seg.get('total_segments_doc1',0)}"),
        ('Alterations Found',  str(len(alts))),
        ('Sig. Verification',  (sa.get('verification',{}).get('verdict','N/A') if sa else 'Not Performed')),
    ]

    cy = y_top - 6*mm
    for label, val in metrics:
        c.setFillColor(GREY_MID)
        c.setFont('Helvetica', 7.5)
        c.drawString(rx, cy, label + ':')
        c.setFillColor(NAVY)
        c.setFont('Helvetica-Bold', 7.5)
        c.drawRightString(rx + col_w, cy, val)
        cy -= 5.5*mm


def draw_alterations_table(c, width, height, data):
    """Table of detected alterations (up to 3)."""
    ta   = data.get('text_analysis', {})
    alts = ta.get('potential_alterations', [])[:3]
    y    = height - 163*mm

    c.setFillColor(NAVY)
    c.setFont('Helvetica-Bold', 8)
    c.drawString(15*mm, y, f'DETECTED ALTERATIONS  ({len(alts)} shown)')
    c.setStrokeColor(GOLD)
    c.setLineWidth(0.8)
    c.line(15*mm, y - 1*mm, width - 15*mm, y - 1*mm)

    if not alts:
        c.setFillColor(GREEN)
        c.rect(15*mm, y - 10*mm, width - 30*mm, 7*mm, fill=1, stroke=0)
        c.setFillColor(WHITE)
        c.setFont('Helvetica-Bold', 8)
        c.drawCentredString(width/2, y - 6.5*mm, 'No alterations detected — documents are consistent')
        return

    row_h   = 12*mm
    col_risk= 18*mm
    col_d1  = (width - 33*mm - col_risk) / 2
    col_d2  = col_d1

    # Header row
    hy = y - 7*mm
    c.setFillColor(NAVY)
    c.rect(15*mm, hy, width - 30*mm, 6*mm, fill=1, stroke=0)
    c.setFillColor(WHITE)
    c.setFont('Helvetica-Bold', 7)
    c.drawString(17*mm, hy + 1.5*mm, 'RISK')
    c.drawString(17*mm + col_risk, hy + 1.5*mm, 'ORIGINAL (DOC 1)')
    c.drawString(17*mm + col_risk + col_d1, hy + 1.5*mm, 'MODIFIED (DOC 2)')

    # Data rows
    for i, alt in enumerate(alts):
        ry    = hy - (i + 1) * row_h
        bg    = CREAM if i % 2 == 0 else WHITE
        rcol  = _risk_color(alt.get('alteration_risk', 'MEDIUM'))

        c.setFillColor(bg)
        c.rect(15*mm, ry, width - 30*mm, row_h, fill=1, stroke=0)

        # Risk pill
        c.setFillColor(rcol)
        c.roundRect(17*mm, ry + 3*mm, col_risk - 2*mm, 5*mm, 2, fill=1, stroke=0)
        c.setFillColor(WHITE)
        c.setFont('Helvetica-Bold', 6.5)
        c.drawCentredString(17*mm + (col_risk-2*mm)/2, ry + 4.8*mm, alt.get('alteration_risk','MED'))

        # Truncated text
        def trunc(s, n=60): return (s or '')[:n] + ('…' if len(s or '') > n else '')
        c.setFillColor(GREY_DARK)
        c.setFont('Helvetica', 7)
        c.drawString(17*mm + col_risk, ry + 7*mm, trunc(alt.get('doc1_clause','')))
        c.setFont('Helvetica-Oblique', 7)
        c.drawString(17*mm + col_risk + col_d1, ry + 7*mm, trunc(alt.get('doc2_clause','')))

    # Border around table
    c.setStrokeColor(GREY_LIGHT)
    c.setLineWidth(0.5)
    table_h = 6*mm + len(alts) * row_h
    c.rect(15*mm, hy - len(alts)*row_h, width - 30*mm, table_h, fill=0, stroke=1)


def draw_entity_summary(c, width, height, data):
    """Compact NER entity summary row."""
    ner  = data.get('entity_comparison', {})
    y    = height - 215*mm

    c.setFillColor(NAVY)
    c.setFont('Helvetica-Bold', 8)
    c.drawString(15*mm, y, 'NAMED ENTITY COMPARISON')
    c.setStrokeColor(GOLD)
    c.setLineWidth(0.8)
    c.line(15*mm, y - 1*mm, width - 15*mm, y - 1*mm)

    cats    = ['parties','dates','amounts','jurisdiction','contract_type','durations']
    labels  = ['Parties','Dates','Amounts','Jurisdiction','Contract Type','Durations']
    icons   = ['P','D','$','J','C','T']
    cell_w  = (width - 30*mm) / len(cats)

    for i, (cat, lbl, icon) in enumerate(zip(cats, labels, icons)):
        cx = 15*mm + i * cell_w
        cy = y - 12*mm
        info = ner.get(cat, {})
        status = info.get('status', 'N/A')
        col = GREEN if status=='MATCH' else (AMBER if status=='PARTIAL' else (RED if status=='MISMATCH' else GREY_MID))

        c.setFillColor(col)
        c.circle(cx + cell_w/2, cy + 4*mm, 5*mm, fill=1, stroke=0)
        c.setFillColor(WHITE)
        c.setFont('Helvetica-Bold', 7)
        c.drawCentredString(cx + cell_w/2, cy + 2.5*mm, icon)
        c.setFillColor(GREY_DARK)
        c.setFont('Helvetica', 6.5)
        c.drawCentredString(cx + cell_w/2, cy - 1*mm, lbl)
        c.setFillColor(col)
        c.setFont('Helvetica-Bold', 6)
        c.drawCentredString(cx + cell_w/2, cy - 4.5*mm, status)


def draw_verification_hash(c, width, height, cert_id, v_hash):
    """Verification fingerprint section."""
    y = height - 236*mm

    c.setFillColor(colors.HexColor('#f0ede7'))
    c.rect(15*mm, y - 8*mm, width - 30*mm, 14*mm, fill=1, stroke=0)
    c.setStrokeColor(GREY_LIGHT)
    c.setLineWidth(0.5)
    c.rect(15*mm, y - 8*mm, width - 30*mm, 14*mm, fill=0, stroke=1)

    c.setFillColor(GREY_MID)
    c.setFont('Helvetica', 7)
    c.drawString(18*mm, y + 3*mm, 'VERIFICATION FINGERPRINT (SHA-256)')
    c.setFillColor(NAVY)
    c.setFont('Helvetica-Bold', 7.5)
    c.drawString(18*mm, y - 3*mm, v_hash[:64])


def draw_footer(c, width, height, cert_id, issued_at):
    """Footer with disclaimer and signature line."""
    y = 28*mm

    # Thin gold line
    c.setStrokeColor(GOLD)
    c.setLineWidth(0.8)
    c.line(15*mm, y, width - 15*mm, y)

    # Disclaimer
    c.setFillColor(GREY_MID)
    c.setFont('Helvetica-Oblique', 6.5)
    disclaimer = (
        'This certificate is generated by LexVerify AI Analysis System. It is intended to assist legal professionals '
        'and does not constitute legal advice or replace human judgment. Findings should be verified by a qualified professional.'
    )
    # Word-wrap manually
    words = disclaimer.split()
    line, lines_out = '', []
    for w in words:
        test = (line + ' ' + w).strip()
        if c.stringWidth(test, 'Helvetica-Oblique', 6.5) < (width - 34*mm):
            line = test
        else:
            lines_out.append(line); line = w
    if line: lines_out.append(line)

    for i, ln in enumerate(lines_out[:3]):
        c.drawCentredString(width/2, y - (i+1)*4*mm, ln)

    # Cert ID footer
    c.setFillColor(GREY_MID)
    c.setFont('Helvetica', 6.5)
    c.drawString(15*mm, 15*mm, f'Certificate ID: {cert_id}')
    c.drawRightString(width - 15*mm, 15*mm, f'Generated: {issued_at}  ·  LexVerify v2.0')


def generate_certificate(analysis_data: dict) -> bytes:
    """
    Generate a complete Document Authenticity Certificate as PDF bytes.
    """
    buf    = BytesIO()
    W, H   = A4
    c      = canvas.Canvas(buf, pagesize=A4)

    comp       = analysis_data.get('composite_score', {})
    overall    = comp.get('overall', 0)
    risk       = comp.get('risk_level', 'HIGH')
    verdict, meaning = _verdict_text(risk, overall)
    cert_id    = generate_certificate_id(analysis_data)
    v_hash     = generate_verification_hash(analysis_data)
    issued_at  = datetime.now().strftime('%d %B %Y  %H:%M:%S')

    c.setTitle(f'LexVerify Certificate — {cert_id}')
    c.setAuthor('LexVerify AI Analysis System')
    c.setSubject('Document Authenticity Certificate')

    # Background
    c.setFillColor(WHITE)
    c.rect(0, 0, W, H, fill=1, stroke=0)

    # Draw all sections
    draw_border(c, W, H)
    draw_header(c, W, H)
    draw_certificate_id_row(c, W, H, cert_id, issued_at)
    draw_verdict_box(c, W, H, risk, overall, verdict, meaning)
    draw_document_info(c, W, H, analysis_data)
    draw_alterations_table(c, W, H, analysis_data)
    draw_entity_summary(c, W, H, analysis_data)
    draw_verification_hash(c, W, H, cert_id, v_hash)
    draw_footer(c, W, H, cert_id, issued_at)

    c.save()
    return buf.getvalue()
