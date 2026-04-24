"""
PDF Report Generator
Generates professional analysis reports using ReportLab.
"""

import io
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                 TableStyle, HRFlowable, PageBreak)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

# ── Colour palette ────────────────────────────────────────────────────────────
NAVY   = colors.HexColor('#0a0f1e')
GOLD   = colors.HexColor('#c9a84c')
GREEN  = colors.HexColor('#3d9b6e')
RED    = colors.HexColor('#c24444')
ORANGE = colors.HexColor('#d4892a')
BLUE   = colors.HexColor('#3278b5')
LGREY  = colors.HexColor('#f5f0e8')
DGREY  = colors.HexColor('#4a4a4a')


def _styles():
    base = getSampleStyleSheet()
    return {
        'title': ParagraphStyle('title', fontSize=22, textColor=NAVY,
                                fontName='Helvetica-Bold', spaceAfter=6,
                                alignment=TA_CENTER),
        'subtitle': ParagraphStyle('subtitle', fontSize=11, textColor=DGREY,
                                   fontName='Helvetica', spaceAfter=4,
                                   alignment=TA_CENTER),
        'h1': ParagraphStyle('h1', fontSize=14, textColor=NAVY,
                              fontName='Helvetica-Bold', spaceBefore=14, spaceAfter=6),
        'h2': ParagraphStyle('h2', fontSize=11, textColor=DGREY,
                              fontName='Helvetica-Bold', spaceBefore=8, spaceAfter=4),
        'body': ParagraphStyle('body', fontSize=9, textColor=DGREY,
                               fontName='Helvetica', spaceAfter=4, leading=14),
        'small': ParagraphStyle('small', fontSize=8, textColor=colors.grey,
                                fontName='Helvetica', spaceAfter=2),
        'verdict': ParagraphStyle('verdict', fontSize=13, fontName='Helvetica-Bold',
                                  alignment=TA_CENTER, spaceAfter=4),
        'mono': ParagraphStyle('mono', fontSize=8, fontName='Courier',
                               textColor=DGREY, spaceAfter=2, leading=12),
    }


def _risk_color(risk):
    return {
        'LOW': GREEN, 'MEDIUM': ORANGE,
        'HIGH': RED,  'CRITICAL': RED
    }.get(risk, BLUE)


def _verdict_color(verdict):
    v = (verdict or '').upper()
    if any(x in v for x in ['GENUINE', 'SIMILAR', 'HIGH']):
        return GREEN
    if any(x in v for x in ['SUSPICIOUS', 'PARTIAL', 'MEDIUM']):
        return ORANGE
    return RED


def _score_bar_table(label, score, width=320):
    """Returns a small table showing a label + filled bar + percentage."""
    pct = int(round(score * 100))
    filled = int(width * score)
    empty  = width - filled
    bar_color = GREEN if pct >= 70 else (ORANGE if pct >= 40 else RED)

    bar_data = [['']]
    bar_table = Table(bar_data, colWidths=[filled or 1], rowHeights=[8])
    bar_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), bar_color),
        ('GRID', (0,0), (-1,-1), 0, bar_color),
    ]))

    return Table(
        [[Paragraph(f'<b>{label}</b>', ParagraphStyle('bl', fontSize=8,
                    fontName='Helvetica', textColor=DGREY)),
          bar_table,
          Paragraph(f'<b>{pct}%</b>', ParagraphStyle('pct', fontSize=8,
                    fontName='Helvetica-Bold', textColor=bar_color,
                    alignment=TA_RIGHT))]],
        colWidths=[130, width, 40],
        rowHeights=[16]
    )


def generate_report(analysis_data: dict) -> bytes:
    """
    Generate a PDF report from analysis data.
    Returns PDF as bytes.
    """
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            leftMargin=2*cm, rightMargin=2*cm,
                            topMargin=2*cm, bottomMargin=2*cm)
    S = _styles()
    story = []
    now = datetime.now().strftime('%d %B %Y, %H:%M')

    # ── Cover header ──────────────────────────────────────────────────────────
    story.append(Spacer(1, 0.3*cm))

    # Logo bar
    logo_data = [['LexVerify', 'Legal Document Analysis Report']]
    logo_table = Table(logo_data, colWidths=[8*cm, 9*cm])
    logo_table.setStyle(TableStyle([
        ('BACKGROUND',  (0,0), (0,0), NAVY),
        ('BACKGROUND',  (1,0), (1,0), GOLD),
        ('TEXTCOLOR',   (0,0), (0,0), colors.white),
        ('TEXTCOLOR',   (1,0), (1,0), NAVY),
        ('FONTNAME',    (0,0), (-1,-1), 'Helvetica-Bold'),
        ('FONTSIZE',    (0,0), (-1,-1), 13),
        ('ALIGN',       (0,0), (-1,-1), 'CENTER'),
        ('VALIGN',      (0,0), (-1,-1), 'MIDDLE'),
        ('ROWBACKGROUNDS', (0,0), (-1,-1), [None]),
        ('TOPPADDING',  (0,0), (-1,-1), 10),
        ('BOTTOMPADDING',(0,0),(-1,-1), 10),
    ]))
    story.append(logo_table)
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(f'Generated: {now}', S['subtitle']))
    story.append(HRFlowable(width='100%', thickness=2, color=GOLD, spaceAfter=12))

    # ── Composite score box ───────────────────────────────────────────────────
    comp = analysis_data.get('composite_score', {})
    overall  = comp.get('overall', 0)
    risk     = comp.get('risk_level', 'UNKNOWN')
    rec      = comp.get('recommendation', '')
    text_auth = comp.get('text_authenticity', 0)
    sig_auth  = comp.get('signature_authenticity')

    risk_col = _risk_color(risk)

    score_rows = [
        [Paragraph('<b>Overall Score</b>', S['h2']),
         Paragraph(f'<b>{overall}%</b>',
                   ParagraphStyle('sc', fontSize=28, fontName='Helvetica-Bold',
                                  textColor=risk_col, alignment=TA_CENTER)),
         Paragraph('<b>Risk Level</b>', S['h2']),
         Paragraph(f'<b>{risk}</b>',
                   ParagraphStyle('rk', fontSize=18, fontName='Helvetica-Bold',
                                  textColor=risk_col, alignment=TA_CENTER))],
    ]
    score_tbl = Table(score_rows, colWidths=[4*cm, 5*cm, 4*cm, 4*cm])
    score_tbl.setStyle(TableStyle([
        ('BACKGROUND',   (0,0), (-1,-1), LGREY),
        ('ALIGN',        (0,0), (-1,-1), 'CENTER'),
        ('VALIGN',       (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING',   (0,0), (-1,-1), 12),
        ('BOTTOMPADDING',(0,0), (-1,-1), 12),
        ('ROUNDEDCORNERS', (0,0), (-1,-1), [4,4,4,4]),
        ('BOX',          (0,0), (-1,-1), 1, GOLD),
    ]))
    story.append(score_tbl)
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph(f'<b>Recommendation:</b> {rec}', S['body']))
    story.append(HRFlowable(width='100%', thickness=1, color=LGREY, spaceAfter=10))

    # ── Text analysis ─────────────────────────────────────────────────────────
    ta = analysis_data.get('text_analysis', {})
    if ta:
        story.append(Paragraph('Text Similarity Analysis', S['h1']))

        sim = ta.get('similarity', {})
        doc1 = ta.get('doc1_info', {})
        doc2 = ta.get('doc2_info', {})

        # Doc info table
        doc_data = [
            ['', 'Document 1', 'Document 2'],
            ['Filename', doc1.get('filename','—'), doc2.get('filename','—')],
            ['Word Count', str(doc1.get('word_count','—')), str(doc2.get('word_count','—'))],
            ['Segments', str(doc1.get('segment_count','—')), str(doc2.get('segment_count','—'))],
        ]
        doc_tbl = Table(doc_data, colWidths=[4*cm, 8*cm, 8*cm-0.1*cm])
        doc_tbl.setStyle(TableStyle([
            ('BACKGROUND',   (0,0), (-1,0), NAVY),
            ('TEXTCOLOR',    (0,0), (-1,0), colors.white),
            ('FONTNAME',     (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE',     (0,0), (-1,-1), 8),
            ('BACKGROUND',   (0,1), (0,-1), LGREY),
            ('FONTNAME',     (0,1), (0,-1), 'Helvetica-Bold'),
            ('ROWBACKGROUNDS',(1,1), (-1,-1), [colors.white, LGREY]),
            ('GRID',         (0,0), (-1,-1), 0.5, colors.lightgrey),
            ('ALIGN',        (1,0), (-1,-1), 'CENTER'),
            ('TOPPADDING',   (0,0), (-1,-1), 5),
            ('BOTTOMPADDING',(0,0), (-1,-1), 5),
        ]))
        story.append(doc_tbl)
        story.append(Spacer(1, 0.3*cm))

        # Verdict
        verdict = sim.get('verdict', 'UNKNOWN')
        v_color = _verdict_color(verdict)
        story.append(Paragraph(
            f'Verdict: <font color="#{v_color.hexval()[2:]}"><b>{verdict.replace("_"," ")}</b></font>',
            S['verdict']))

        # Score bars
        story.append(_score_bar_table('Overall Similarity', sim.get('score', 0)))
        story.append(Spacer(1, 2))
        story.append(_score_bar_table('TF-IDF Semantic', sim.get('tfidf_similarity', 0)))
        story.append(Spacer(1, 2))
        story.append(_score_bar_table('Sequence Match', sim.get('sequence_similarity', 0)))
        story.append(Spacer(1, 2))
        story.append(_score_bar_table('Keyword Overlap', sim.get('keyword_overlap', 0)))
        story.append(Spacer(1, 0.4*cm))

        # Segment summary
        seg = ta.get('segment_analysis', {}).get('summary', {})
        if seg:
            story.append(Paragraph('Segment Analysis Summary', S['h2']))
            seg_data = [
                ['Metric', 'Value'],
                ['Total Segments (Doc 1)', str(seg.get('total_segments_doc1', 0))],
                ['Total Segments (Doc 2)', str(seg.get('total_segments_doc2', 0))],
                ['Matching Segments', str(seg.get('matching_segments', 0))],
                ['Mismatched Segments', str(seg.get('mismatched_segments', 0))],
                ['Match Rate', f"{seg.get('match_rate', 0)*100:.1f}%"],
            ]
            seg_tbl = Table(seg_data, colWidths=[9*cm, 8*cm])
            seg_tbl.setStyle(TableStyle([
                ('BACKGROUND',    (0,0), (-1,0), NAVY),
                ('TEXTCOLOR',     (0,0), (-1,0), colors.white),
                ('FONTNAME',      (0,0), (-1,0), 'Helvetica-Bold'),
                ('FONTSIZE',      (0,0), (-1,-1), 8),
                ('ROWBACKGROUNDS',(0,1), (-1,-1), [colors.white, LGREY]),
                ('GRID',          (0,0), (-1,-1), 0.5, colors.lightgrey),
                ('ALIGN',         (1,0), (-1,-1), 'CENTER'),
                ('TOPPADDING',    (0,0), (-1,-1), 5),
                ('BOTTOMPADDING', (0,0), (-1,-1), 5),
            ]))
            story.append(seg_tbl)
            story.append(Spacer(1, 0.3*cm))

        # Alterations
        alts = ta.get('potential_alterations', [])
        if alts:
            story.append(Paragraph(f'Potential Alterations Detected ({len(alts)})', S['h2']))
            for i, a in enumerate(alts[:5], 1):
                risk_label = a.get('alteration_risk', 'MEDIUM')
                rc = RED if risk_label == 'HIGH' else ORANGE
                alt_data = [
                    [Paragraph(f'<b>#{i} — {risk_label} RISK</b>',
                               ParagraphStyle('ar', fontSize=8, fontName='Helvetica-Bold',
                                              textColor=rc)), ''],
                    [Paragraph('<b>Document 1:</b>', S['small']),
                     Paragraph('<b>Document 2:</b>', S['small'])],
                    [Paragraph(a.get('doc1_clause','')[:200], S['mono']),
                     Paragraph(a.get('doc2_clause','')[:200], S['mono'])],
                ]
                alt_tbl = Table(alt_data, colWidths=[8.5*cm, 8.5*cm])
                alt_tbl.setStyle(TableStyle([
                    ('SPAN',         (0,0), (-1,0)),
                    ('BACKGROUND',   (0,0), (-1,0), colors.HexColor('#fff0f0')),
                    ('BACKGROUND',   (0,1), (-1,-1), colors.white),
                    ('GRID',         (0,0), (-1,-1), 0.5, colors.lightgrey),
                    ('BOX',          (0,0), (-1,-1), 1, rc),
                    ('TOPPADDING',   (0,0), (-1,-1), 4),
                    ('BOTTOMPADDING',(0,0), (-1,-1), 4),
                    ('LEFTPADDING',  (0,0), (-1,-1), 6),
                ]))
                story.append(alt_tbl)
                story.append(Spacer(1, 4))

        story.append(HRFlowable(width='100%', thickness=1, color=LGREY, spaceAfter=10))

    # ── Signature analysis ────────────────────────────────────────────────────
    sa = analysis_data.get('signature_analysis')
    if sa:
        story.append(Paragraph('Signature Verification', S['h1']))
        vr = sa.get('verification', {})
        sig_verdict = vr.get('verdict', 'UNKNOWN')
        sig_score   = vr.get('similarity_score', 0)
        sv_color    = _verdict_color(sig_verdict)

        # Signature info
        ref_sig  = sa.get('reference', {})
        test_sig = sa.get('test', {})
        sig_info = [
            ['', 'Reference Signature', 'Test Signature'],
            ['Filename', ref_sig.get('filename','—'), test_sig.get('filename','—')],
            ['Quality',  ref_sig.get('quality','—'),  test_sig.get('quality','—')],
            ['Complexity', ref_sig.get('complexity','—'), test_sig.get('complexity','—')],
            ['Ink Density', f"{ref_sig.get('ink_density',0)*100:.1f}%",
             f"{test_sig.get('ink_density',0)*100:.1f}%"],
        ]
        sig_tbl = Table(sig_info, colWidths=[4*cm, 8*cm, 8*cm-0.1*cm])
        sig_tbl.setStyle(TableStyle([
            ('BACKGROUND',   (0,0), (-1,0), NAVY),
            ('TEXTCOLOR',    (0,0), (-1,0), colors.white),
            ('FONTNAME',     (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE',     (0,0), (-1,-1), 8),
            ('BACKGROUND',   (0,1), (0,-1), LGREY),
            ('FONTNAME',     (0,1), (0,-1), 'Helvetica-Bold'),
            ('ROWBACKGROUNDS',(1,1), (-1,-1), [colors.white, LGREY]),
            ('GRID',         (0,0), (-1,-1), 0.5, colors.lightgrey),
            ('ALIGN',        (1,0), (-1,-1), 'CENTER'),
            ('TOPPADDING',   (0,0), (-1,-1), 5),
            ('BOTTOMPADDING',(0,0), (-1,-1), 5),
        ]))
        story.append(sig_tbl)
        story.append(Spacer(1, 0.3*cm))

        story.append(Paragraph(
            f'Verdict: <font color="#{sv_color.hexval()[2:]}"><b>{sig_verdict.replace("_"," ")}</b></font>  '
            f'— Similarity: <b>{sig_score*100:.1f}%</b>', S['verdict']))

        # Feature scores
        for feat, val in vr.get('feature_scores', {}).items():
            story.append(_score_bar_table(feat.replace('_',' ').title(), val))
            story.append(Spacer(1, 2))

        story.append(Spacer(1, 0.2*cm))
        story.append(Paragraph(f'<b>Recommendation:</b> {sa.get("recommendation","")}', S['body']))

    # ── Footer ────────────────────────────────────────────────────────────────
    story.append(Spacer(1, 0.5*cm))
    story.append(HRFlowable(width='100%', thickness=1, color=GOLD, spaceAfter=6))
    story.append(Paragraph(
        f'LexVerify — Legal Document Similarity System | {now} | Confidential',
        ParagraphStyle('footer', fontSize=7, textColor=colors.grey,
                       alignment=TA_CENTER)))

    doc.build(story)
    buf.seek(0)
    return buf.read()
