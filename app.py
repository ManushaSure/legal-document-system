"""
Legal Document Similarity Matching System
Flask Application - Main Entry Point
"""

import os
import json
import uuid
import logging
from pathlib import Path
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename

from text_processor import DocumentProcessor
from similarity_engine import TextSimilarityEngine
from signature_verifier import SignatureVerifier
from ner_engine import LegalNEREngine, generate_case_summary
from certificate_generator import generate_certificate
from audit_log import log_analysis, get_audit_log, clear_audit_log

# ── Setup ────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB limit
app.config['UPLOAD_FOLDER'] = 'uploads'

ALLOWED_TEXT_EXTS = {'pdf', 'docx', 'txt'}
ALLOWED_IMAGE_EXTS = {'png', 'jpg', 'jpeg', 'tiff', 'bmp'}
ALLOWED_ALL = ALLOWED_TEXT_EXTS | ALLOWED_IMAGE_EXTS

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ── Initialize modules ───────────────────────────────────────────────────────
doc_processor = DocumentProcessor()
similarity_engine = TextSimilarityEngine()
signature_verifier = SignatureVerifier()
ner_engine = LegalNEREngine()


def allowed_file(filename, allowed=None):
    allowed = allowed or ALLOWED_ALL
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed


def save_upload(file) -> str:
    """Save uploaded file and return path."""
    ext = file.filename.rsplit('.', 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    path = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)
    file.save(path)
    return path


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'message': 'Legal Document Similarity System is running'})


@app.route('/api/compare-text', methods=['POST'])
def compare_text():
    """
    Compare two documents for textual similarity.
    Expects: doc1, doc2 (file uploads)
    """
    if 'doc1' not in request.files or 'doc2' not in request.files:
        return jsonify({'error': 'Both doc1 and doc2 files are required'}), 400

    doc1_file = request.files['doc1']
    doc2_file = request.files['doc2']

    if not doc1_file.filename or not doc2_file.filename:
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(doc1_file.filename) or not allowed_file(doc2_file.filename):
        return jsonify({'error': 'Unsupported file format. Use PDF, DOCX, TXT, or image files.'}), 400

    path1, path2 = None, None
    try:
        path1 = save_upload(doc1_file)
        path2 = save_upload(doc2_file)

        # Extract text
        result1 = doc_processor.extract_text(path1)
        result2 = doc_processor.extract_text(path2)

        if result1.get('error'):
            return jsonify({'error': f'Doc1 error: {result1["error"]}'}), 400
        if result2.get('error'):
            return jsonify({'error': f'Doc2 error: {result2["error"]}'}), 400

        text1 = result1['text']
        text2 = result2['text']

        if len(text1) < 10:
            return jsonify({'error': 'Document 1 appears empty or unreadable'}), 400
        if len(text2) < 10:
            return jsonify({'error': 'Document 2 appears empty or unreadable'}), 400

        # Compute similarity
        overall = similarity_engine.compute_document_similarity(text1, text2)
        segments = similarity_engine.compare_segments(result1['segments'], result2['segments'])
        alterations = similarity_engine.detect_alterations(text1, text2)

        return jsonify({
            'success': True,
            'doc1': {
                'filename': doc1_file.filename,
                'word_count': result1['metadata'].get('word_count', 0),
                'segment_count': result1['metadata'].get('segment_count', 0)
            },
            'doc2': {
                'filename': doc2_file.filename,
                'word_count': result2['metadata'].get('word_count', 0),
                'segment_count': result2['metadata'].get('segment_count', 0)
            },
            'similarity': overall,
            'segment_analysis': segments,
            'potential_alterations': alterations,
            'authenticity_score': _compute_text_auth_score(overall, alterations)
        })

    except Exception as e:
        logger.error(f"Error in compare_text: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500
    finally:
        for p in [path1, path2]:
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except:
                    pass


@app.route('/api/verify-signature', methods=['POST'])
def verify_signature():
    """
    Verify signature authenticity.
    Expects: ref_sig (reference/genuine), test_sig (signature under test)
    """
    if 'ref_sig' not in request.files or 'test_sig' not in request.files:
        return jsonify({'error': 'Both ref_sig and test_sig image files are required'}), 400

    ref_file = request.files['ref_sig']
    test_file = request.files['test_sig']

    if not allowed_file(ref_file.filename, ALLOWED_IMAGE_EXTS) or \
       not allowed_file(test_file.filename, ALLOWED_IMAGE_EXTS):
        return jsonify({'error': 'Signature files must be image format (PNG, JPG, JPEG, TIFF, BMP)'}), 400

    ref_path, test_path = None, None
    try:
        ref_path = save_upload(ref_file)
        test_path = save_upload(test_file)

        # Analyze signatures
        ref_analysis = signature_verifier.analyze_single_signature(ref_path)
        test_analysis = signature_verifier.analyze_single_signature(test_path)

        # Compare
        comparison = signature_verifier.verify_from_files(ref_path, test_path)

        return jsonify({
            'success': True,
            'reference_signature': {
                'filename': ref_file.filename,
                **ref_analysis
            },
            'test_signature': {
                'filename': test_file.filename,
                **test_analysis
            },
            'verification_result': comparison,
            'recommendation': _get_signature_recommendation(comparison)
        })

    except Exception as e:
        logger.error(f"Error in verify_signature: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500
    finally:
        for p in [ref_path, test_path]:
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except:
                    pass


@app.route('/api/full-analysis', methods=['POST'])
def full_analysis():
    """
    Full document analysis: text similarity + optional signature verification.
    Expects: doc1, doc2 (documents), ref_sig (optional), test_sig (optional)
    """
    if 'doc1' not in request.files or 'doc2' not in request.files:
        return jsonify({'error': 'Both doc1 and doc2 are required'}), 400

    paths = {}
    try:
        # Save all files
        for field in ['doc1', 'doc2', 'ref_sig', 'test_sig']:
            if field in request.files and request.files[field].filename:
                f = request.files[field]
                if allowed_file(f.filename):
                    paths[field] = save_upload(f)

        result = {'success': True, 'analysis_type': 'FULL'}

        # ── Text analysis ──
        r1 = doc_processor.extract_text(paths['doc1'])
        r2 = doc_processor.extract_text(paths['doc2'])

        text1 = r1.get('text', '')
        text2 = r2.get('text', '')

        text_similarity = similarity_engine.compute_document_similarity(text1, text2)
        segment_analysis = similarity_engine.compare_segments(r1.get('segments', []), r2.get('segments', []))
        alterations = similarity_engine.detect_alterations(text1, text2)

        result['text_analysis'] = {
            'doc1_info': {'filename': request.files['doc1'].filename, **r1.get('metadata', {})},
            'doc2_info': {'filename': request.files['doc2'].filename, **r2.get('metadata', {})},
            'similarity': text_similarity,
            'segment_analysis': segment_analysis,
            'potential_alterations': alterations
        }

        # ── Signature analysis (if provided) ──
        if 'ref_sig' in paths and 'test_sig' in paths:
            ref_analysis = signature_verifier.analyze_single_signature(paths['ref_sig'])
            test_analysis = signature_verifier.analyze_single_signature(paths['test_sig'])
            comparison = signature_verifier.verify_from_files(paths['ref_sig'], paths['test_sig'])

            result['signature_analysis'] = {
                'reference': {'filename': request.files['ref_sig'].filename, **ref_analysis},
                'test': {'filename': request.files['test_sig'].filename, **test_analysis},
                'verification': comparison,
                'recommendation': _get_signature_recommendation(comparison)
            }
            result['analysis_type'] = 'FULL_WITH_SIGNATURE'
        else:
            result['signature_analysis'] = None

        # ── Composite score ──
        text_auth = _compute_text_auth_score(text_similarity, alterations)
        sig_auth = None
        if result['signature_analysis']:
            sig_score = result['signature_analysis']['verification'].get('similarity_score', 0)
            sig_auth = round(sig_score * 100, 1)

        composite = _compute_composite_score(text_auth, sig_auth)
        result['composite_score'] = composite

        return jsonify(result)

    except Exception as e:
        logger.error(f"Error in full_analysis: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500
    finally:
        for p in paths.values():
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except:
                    pass


@app.route('/api/demo', methods=['GET'])
def demo():
    """Return demo analysis results for UI testing."""
    return jsonify({
        'success': True,
        'analysis_type': 'DEMO',
        'text_analysis': {
            'doc1_info': {'filename': 'contract_v1.pdf', 'word_count': 1240, 'segment_count': 18},
            'doc2_info': {'filename': 'contract_v2.pdf', 'word_count': 1265, 'segment_count': 19},
            'similarity': {
                'score': 0.7823,
                'tfidf_similarity': 0.8102,
                'sequence_similarity': 0.7651,
                'keyword_overlap': 0.6892,
                'verdict': 'SIMILAR'
            },
            'segment_analysis': {
                'summary': {
                    'total_segments_doc1': 18,
                    'total_segments_doc2': 19,
                    'matching_segments': 12,
                    'mismatched_segments': 6,
                    'match_rate': 0.6667
                },
                'matches': [
                    {'doc1_segment': 1, 'doc1_text': 'This Agreement is entered into as of January 1, 2025...', 'similarity_score': 0.9542, 'status': 'EXACT_MATCH'},
                    {'doc1_segment': 2, 'doc1_text': 'The parties agree to the following terms and conditions...', 'similarity_score': 0.8821, 'status': 'NEAR_MATCH'},
                ],
                'mismatches': [
                    {'doc1_segment': 5, 'doc1_text': 'Payment shall be made within 30 days of invoice...', 'similarity_score': 0.4231, 'status': 'PARTIALLY_MATCHING'},
                ]
            },
            'potential_alterations': [
                {'doc1_clause': 'The total compensation shall be $50,000 per annum...', 'doc2_clause': 'The total compensation shall be $75,000 per annum...', 'alteration_risk': 'HIGH', 'sequence_similarity': 0.821}
            ]
        },
        'signature_analysis': {
            'reference': {'filename': 'signature_ref.png', 'quality': 'GOOD', 'complexity': 'HIGH', 'ink_density': 0.142},
            'test': {'filename': 'signature_test.png', 'quality': 'GOOD', 'complexity': 'MEDIUM', 'ink_density': 0.118},
            'verification': {
                'similarity_score': 0.7234,
                'verdict': 'LIKELY_GENUINE',
                'confidence': 0.8681,
                'feature_scores': {
                    'geometric': 0.8102,
                    'texture': 0.7231,
                    'profile': 0.6981,
                    'gradient': 0.7542,
                    'pixel_density': 0.6892
                },
                'is_genuine': True
            },
            'recommendation': 'Signature appears legitimate. Minor variations detected — normal for handwritten signatures.'
        },
        'composite_score': {
            'text_authenticity': 72.3,
            'signature_authenticity': 72.3,
            'overall': 72.3,
            'risk_level': 'MEDIUM',
            'recommendation': 'Document requires manual review. Some discrepancies detected.'
        }
    })


# ── Helper functions ──────────────────────────────────────────────────────────

def _compute_text_auth_score(similarity: dict, alterations: list) -> float:
    """Compute text authenticity percentage."""
    base = similarity.get('score', 0) * 100
    alteration_penalty = len(alterations) * 5
    high_risk = sum(1 for a in alterations if a.get('alteration_risk') == 'HIGH')
    alteration_penalty += high_risk * 10
    return max(0, round(base - alteration_penalty, 1))


def _get_signature_recommendation(comparison: dict) -> str:
    verdict = comparison.get('verdict', 'UNKNOWN')
    score = comparison.get('similarity_score', 0)
    messages = {
        'GENUINE': 'Signature verified as genuine with high confidence.',
        'LIKELY_GENUINE': 'Signature appears legitimate. Minor variations detected — normal for handwritten signatures.',
        'SUSPICIOUS': 'Signature shows suspicious patterns. Manual expert review recommended.',
        'FORGED': 'HIGH RISK: Signature appears to be forged or manipulated. Immediate review required.',
        'UNABLE_TO_ANALYZE': 'Signature quality insufficient for automated analysis. Manual review needed.',
        'UNKNOWN': 'Unable to determine signature authenticity. Please check image quality.',
        'ERROR': 'An error occurred during signature analysis.'
    }
    return messages.get(verdict, 'Review required.')


def _compute_composite_score(text_auth: float, sig_auth: float) -> dict:
    if sig_auth is not None:
        overall = round(text_auth * 0.6 + sig_auth * 0.4, 1)
    else:
        overall = round(text_auth, 1)

    if overall >= 80:
        risk = 'LOW'
        rec = 'Document appears authentic. Standard archiving recommended.'
    elif overall >= 60:
        risk = 'MEDIUM'
        rec = 'Document requires manual review. Some discrepancies detected.'
    elif overall >= 40:
        risk = 'HIGH'
        rec = 'Significant issues found. Expert legal review required before acceptance.'
    else:
        risk = 'CRITICAL'
        rec = 'CRITICAL: Document likely fraudulent or heavily altered. Reject and investigate.'

    return {
        'text_authenticity': text_auth,
        'signature_authenticity': sig_auth,
        'overall': overall,
        'risk_level': risk,
        'recommendation': rec
    }



# ── Authenticity Certificate ──────────────────────────────────────────────────
@app.route('/api/generate-certificate', methods=['POST'])
def gen_certificate():
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({'error': 'No analysis data provided'}), 400
        pdf_bytes = generate_certificate(data)
        from flask import send_file
        buf = __import__('io').BytesIO(pdf_bytes)
        buf.seek(0)
        return send_file(
            buf,
            mimetype='application/pdf',
            as_attachment=True,
            download_name='lexverify_certificate.pdf'
        )
    except Exception as e:
        logger.error(f"Certificate generation error: {e}")
        return jsonify({'error': str(e)}), 500

# ── Audit Trail ───────────────────────────────────────────────────────────────
@app.route('/api/audit-log', methods=['GET'])
def get_audit():
    return jsonify({'entries': get_audit_log()})

@app.route('/api/audit-log/clear', methods=['POST'])
def clear_audit():
    clear_audit_log()
    return jsonify({'success': True})

# ── NER Only ──────────────────────────────────────────────────────────────────
@app.route('/api/extract-entities', methods=['POST'])
def extract_entities():
    if 'doc1' not in request.files or 'doc2' not in request.files:
        return jsonify({'error': 'Both documents required'}), 400
    path1, path2 = None, None
    try:
        path1 = save_upload(request.files['doc1'])
        path2 = save_upload(request.files['doc2'])
        r1 = doc_processor.extract_text(path1)
        r2 = doc_processor.extract_text(path2)
        e1 = ner_engine.extract_entities(r1.get('text',''))
        e2 = ner_engine.extract_entities(r2.get('text',''))
        comparison = ner_engine.compare_entities(e1, e2)
        return jsonify({'success': True, 'entities_doc1': e1, 'entities_doc2': e2, 'comparison': comparison})
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        for p in [path1, path2]:
            if p and os.path.exists(p):
                try: os.remove(p)
                except: pass

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)


# ── PDF Report Download ───────────────────────────────────────────────────────
@app.route('/api/download-report', methods=['POST'])
def download_report():
    """Generate and download a PDF report from analysis JSON."""
    try:
        from report_generator import generate_report
        from flask import Response
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        pdf_bytes = generate_report(data)
        return Response(
            pdf_bytes,
            mimetype='application/pdf',
            headers={
                'Content-Disposition': 'attachment; filename=lexverify_report.pdf',
                'Content-Length': len(pdf_bytes)
            }
        )
    except Exception as e:
        logger.error(f"Report generation error: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


# ── Side-by-side Diff ─────────────────────────────────────────────────────────
@app.route('/api/diff', methods=['POST'])
def diff_documents():
    """
    Returns side-by-side diff of two documents with highlighted matches/mismatches.
    Robust version — handles empty segments, extraction failures, all file types.
    """
    if 'doc1' not in request.files or 'doc2' not in request.files:
        return jsonify({'error': 'Please upload both documents.'}), 400

    path1, path2 = None, None
    try:
        path1 = save_upload(request.files['doc1'])
        path2 = save_upload(request.files['doc2'])

        r1 = doc_processor.extract_text(path1)
        r2 = doc_processor.extract_text(path2)

        text1 = r1.get('text', '') or ''
        text2 = r2.get('text', '') or ''

        if len(text1.strip()) < 10:
            return jsonify({'error': f'Could not read Document 1. Got: "{text1[:80]}"'}), 400
        if len(text2.strip()) < 10:
            return jsonify({'error': f'Could not read Document 2. Got: "{text2[:80]}"'}), 400

        # Get segments — fallback: split by sentence if segmenter returns nothing
        segs1 = r1.get('segments', [])
        segs2 = r2.get('segments', [])

        def fallback_segment(text):
            """Split into sentences if paragraph segmenter returned nothing."""
            import re
            parts = re.split(r'(?<=[.!?])\s+', text.strip())
            # Group into chunks of ~3 sentences
            chunks, buf = [], []
            for p in parts:
                p = p.strip()
                if len(p) < 15:
                    continue
                buf.append(p)
                if len(buf) >= 3:
                    chunks.append(' '.join(buf))
                    buf = []
            if buf:
                chunks.append(' '.join(buf))
            # Last resort: split by newline
            if not chunks:
                chunks = [l.strip() for l in text.splitlines() if len(l.strip()) > 15]
            # Ultimate fallback: whole text as one segment
            if not chunks:
                chunks = [text[:500]]
            return chunks

        if not segs1:
            segs1 = fallback_segment(text1)
        if not segs2:
            segs2 = fallback_segment(text2)

        # Compute overall similarity safely
        try:
            overall = similarity_engine.compute_document_similarity(text1, text2)
        except Exception as e:
            logger.warning(f"Similarity engine failed: {e}")
            overall = {'score': 0.0, 'verdict': 'UNKNOWN', 'tfidf_similarity': 0.0,
                       'sequence_similarity': 0.0, 'keyword_overlap': 0.0}

        # Build diff pairs using SequenceMatcher
        from difflib import SequenceMatcher
        diff_pairs = []
        used2 = set()

        for s1 in segs1[:30]:
            best_score = 0.0
            best_j = -1
            for j, s2 in enumerate(segs2[:30]):
                if j in used2:
                    continue
                score = SequenceMatcher(None, s1[:400].lower(), s2[:400].lower()).ratio()
                if score > best_score:
                    best_score = score
                    best_j = j

            status = ('match'   if best_score >= 0.75 else
                      'partial' if best_score >= 0.35 else
                      'missing')

            diff_pairs.append({
                'left':   s1[:300] + ('…' if len(s1) > 300 else ''),
                'right':  (segs2[best_j][:300] + ('…' if len(segs2[best_j]) > 300 else '')) if best_j >= 0 else '',
                'score':  round(best_score, 3),
                'status': status
            })
            if best_j >= 0:
                used2.add(best_j)

        # Add unmatched right-side segments
        for j, s2 in enumerate(segs2[:30]):
            if j not in used2:
                diff_pairs.append({
                    'left':   '',
                    'right':  s2[:300] + ('…' if len(s2) > 300 else ''),
                    'score':  0.0,
                    'status': 'added'
                })

        stats = {
            'matches': sum(1 for d in diff_pairs if d['status'] == 'match'),
            'partial': sum(1 for d in diff_pairs if d['status'] == 'partial'),
            'missing': sum(1 for d in diff_pairs if d['status'] == 'missing'),
            'added':   sum(1 for d in diff_pairs if d['status'] == 'added'),
        }

        return jsonify({
            'success':            True,
            'doc1_name':          request.files['doc1'].filename,
            'doc2_name':          request.files['doc2'].filename,
            'overall_similarity': overall,
            'diff_pairs':         diff_pairs,
            'stats':              stats,
            'segment_counts':     {'doc1': len(segs1), 'doc2': len(segs2)},
        })

    except Exception as e:
        logger.error(f"Diff error: {e}", exc_info=True)
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500
    finally:
        for p in [path1, path2]:
            if p and os.path.exists(p):
                try: os.remove(p)
                except: pass
