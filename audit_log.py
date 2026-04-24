"""
Audit Trail Module
Logs every analysis with timestamp, files, scores, verdict.
Stores in a JSON file for persistence.
"""

import json
import logging
import uuid
from datetime import datetime
from pathlib import Path

AUDIT_FILE = Path('audit_log.json')
logger = logging.getLogger(__name__)


def log_analysis(analysis_type: str, files: list, results: dict) -> str:
    """Log an analysis to the audit trail. Returns the entry ID."""
    try:
        entry_id = str(uuid.uuid4())[:8].upper()
        entry = {
            'id': entry_id,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'type': analysis_type,
            'files': files,
            'overall_score': results.get('composite_score', {}).get('overall'),
            'risk_level': results.get('composite_score', {}).get('risk_level'),
            'text_similarity': round(results.get('text_analysis', {}).get('similarity', {}).get('score', 0) * 100, 1) if results.get('text_analysis') else None,
            'sig_verdict': results.get('signature_analysis', {}).get('verification', {}).get('verdict') if results.get('signature_analysis') else None,
            'alterations': len(results.get('text_analysis', {}).get('potential_alterations', [])),
            'recommendation': results.get('composite_score', {}).get('recommendation', '')[:80],
        }
        # Load existing
        entries = []
        if AUDIT_FILE.exists():
            try:
                entries = json.loads(AUDIT_FILE.read_text())
            except:
                entries = []
        # Prepend new entry (newest first)
        entries.insert(0, entry)
        # Keep last 50
        entries = entries[:50]
        AUDIT_FILE.write_text(json.dumps(entries, indent=2))
        return entry_id
    except Exception as e:
        logger.error(f"Audit log error: {e}")
        return 'ERROR'


def get_audit_log() -> list:
    """Return all audit log entries."""
    try:
        if AUDIT_FILE.exists():
            return json.loads(AUDIT_FILE.read_text())
        return []
    except:
        return []


def clear_audit_log():
    """Clear all audit entries."""
    try:
        AUDIT_FILE.write_text('[]')
        return True
    except:
        return False
