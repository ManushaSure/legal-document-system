"""
Named Entity Recognition Engine
Extracts legal entities: parties, dates, amounts, jurisdiction, contract type.
Uses regex patterns — no external NLP library needed.
"""

import re
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class LegalNEREngine:
    """Extracts named entities from legal documents using regex patterns."""

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)

    def extract_entities(self, text: str) -> dict:
        """Extract all legal entities from document text."""
        if not text:
            return {}
        try:
            return {
                'parties':       self._extract_parties(text),
                'dates':         self._extract_dates(text),
                'amounts':       self._extract_amounts(text),
                'jurisdiction':  self._extract_jurisdiction(text),
                'contract_type': self._extract_contract_type(text),
                'durations':     self._extract_durations(text),
                'obligations':   self._extract_obligations(text),
            }
        except Exception as e:
            self.logger.error(f"NER error: {e}")
            return {}

    def compare_entities(self, entities1: dict, entities2: dict) -> dict:
        """Compare entities between two documents and highlight differences."""
        comparison = {}
        all_keys = set(entities1.keys()) | set(entities2.keys())

        for key in all_keys:
            e1 = set(str(x).lower() for x in entities1.get(key, []))
            e2 = set(str(x).lower() for x in entities2.get(key, []))
            common   = e1 & e2
            only_in1 = e1 - e2
            only_in2 = e2 - e1
            match_rate = len(common) / max(len(e1 | e2), 1)

            comparison[key] = {
                'doc1':       list(entities1.get(key, [])),
                'doc2':       list(entities2.get(key, [])),
                'common':     list(common),
                'only_in_doc1': list(only_in1),
                'only_in_doc2': list(only_in2),
                'match_rate': round(match_rate, 3),
                'status':     'MATCH' if match_rate > 0.8
                              else 'PARTIAL' if match_rate > 0.3
                              else 'MISMATCH'
            }
        return comparison

    # ── Private extractors ────────────────────────────────────────────────────

    def _extract_parties(self, text: str) -> list:
        patterns = [
            r'between\s+([A-Z][A-Za-z\s,\.]+?)\s+(?:and|&)\s+([A-Z][A-Za-z\s,\.]+?)(?:\s*[\(\,\.])',
            r'(?:Party|PARTY|Employer|Employee|Vendor|Client|Buyer|Seller|Licensor|Licensee)\s*[:\-]?\s*([A-Z][A-Za-z\s&,\.]{3,50})',
            r'(?:hereinafter|referred to as)\s+["\']?([A-Z][A-Za-z\s]{2,30})["\']?',
            r'([A-Z][A-Z\s]+(?:LLC|LLP|Inc|Ltd|Corp|Limited|Company|Co\.))',
        ]
        parties = set()
        for p in patterns:
            matches = re.findall(p, text)
            for m in matches:
                if isinstance(m, tuple):
                    for part in m:
                        part = part.strip().strip('.,')
                        if 3 < len(part) < 60:
                            parties.add(part)
                else:
                    m = m.strip().strip('.,')
                    if 3 < len(m) < 60:
                        parties.add(m)
        return list(parties)[:8]

    def _extract_dates(self, text: str) -> list:
        patterns = [
            r'\b(\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4})\b',
            r'\b((?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4})\b',
            r'\b(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})\b',
            r'\b(\d{4}[/\-]\d{1,2}[/\-]\d{1,2})\b',
        ]
        dates = set()
        for p in patterns:
            for m in re.findall(p, text, re.IGNORECASE):
                dates.add(m.strip())
        return list(dates)[:10]

    def _extract_amounts(self, text: str) -> list:
        patterns = [
            r'(?:USD|INR|EUR|GBP|\$|₹|€|£)\s*[\d,]+(?:\.\d{2})?',
            r'[\d,]+(?:\.\d{2})?\s*(?:USD|INR|EUR|GBP|dollars|rupees|euros)',
            r'(?:Rs\.?|INR)\s*[\d,]+(?:\.\d{2})?',
        ]
        amounts = set()
        for p in patterns:
            for m in re.findall(p, text, re.IGNORECASE):
                amounts.add(m.strip())
        return list(amounts)[:8]

    def _extract_jurisdiction(self, text: str) -> list:
        patterns = [
            r'(?:laws? of|jurisdiction of|governed by|courts? of)\s+(?:the\s+)?([A-Z][A-Za-z\s]{3,40})',
            r'(?:State of|Province of)\s+([A-Z][A-Za-z\s]{3,30})',
        ]
        jurisdictions = set()
        for p in patterns:
            for m in re.findall(p, text, re.IGNORECASE):
                j = m.strip().strip('.,')
                if 2 < len(j) < 50:
                    jurisdictions.add(j)
        return list(jurisdictions)[:5]

    def _extract_contract_type(self, text: str) -> list:
        keywords = [
            'Non-Disclosure Agreement', 'NDA', 'Service Agreement',
            'Employment Agreement', 'Lease Agreement', 'Rental Agreement',
            'Purchase Agreement', 'Sale Agreement', 'License Agreement',
            'Partnership Agreement', 'Memorandum of Understanding', 'MOU',
            'Consulting Agreement', 'Contractor Agreement', 'Settlement Agreement',
        ]
        found = []
        for kw in keywords:
            if kw.lower() in text.lower():
                found.append(kw)
        return list(set(found))[:4]

    def _extract_durations(self, text: str) -> list:
        patterns = [
            r'(?:term|period|duration)\s+of\s+([\d]+\s+(?:days?|months?|years?))',
            r'(?:for a period of|valid for|expires? (?:in|after))\s+([\d]+\s+(?:days?|months?|years?))',
            r'([\d]+\s+(?:days?|months?|years?))\s+(?:from|after|following)',
        ]
        durations = set()
        for p in patterns:
            for m in re.findall(p, text, re.IGNORECASE):
                durations.add(m.strip())
        return list(durations)[:5]

    def _extract_obligations(self, text: str) -> list:
        patterns = [
            r'(?:shall|must|agrees? to|obligated to|required to)\s+([\w\s]{5,60}?)(?:\.|;|,)',
        ]
        obligations = []
        for p in patterns:
            for m in re.findall(p, text, re.IGNORECASE):
                o = m.strip()
                if 10 < len(o) < 80:
                    obligations.append(o)
        return list(set(obligations))[:6]


def generate_case_summary(analysis_data: dict) -> str:
    """
    Generate a natural language case summary from analysis results.
    """
    lines = []
    comp = analysis_data.get('composite_score', {})
    ta   = analysis_data.get('text_analysis', {})
    sa   = analysis_data.get('signature_analysis')

    overall  = comp.get('overall', 0)
    risk     = comp.get('risk_level', 'UNKNOWN')
    sim      = ta.get('similarity', {})
    alts     = ta.get('potential_alterations', [])
    seg_sum  = ta.get('segment_analysis', {}).get('summary', {})
    ner_comp = analysis_data.get('entity_comparison', {})

    # Opening
    if overall >= 80:
        lines.append(f"✅ AUTHENTICITY ASSESSMENT: The documents appear AUTHENTIC with a composite score of {overall}%.")
    elif overall >= 60:
        lines.append(f"⚠️ AUTHENTICITY ASSESSMENT: The documents show MODERATE RISK with a composite score of {overall}%. Manual review is advised.")
    else:
        lines.append(f"🚨 AUTHENTICITY ASSESSMENT: The documents are HIGH RISK with a composite score of {overall}%. Immediate review is required.")

    # Text similarity
    score_pct = round((sim.get('score', 0)) * 100, 1)
    verdict   = sim.get('verdict', '').replace('_', ' ').title()
    match_ct  = seg_sum.get('matching_segments', 0)
    total_ct  = seg_sum.get('total_segments_doc1', 0)
    lines.append(f"\n📄 TEXT ANALYSIS: The documents are {score_pct}% similar ({verdict}). {match_ct} of {total_ct} clauses matched.")

    # Alterations
    if alts:
        high = sum(1 for a in alts if a.get('alteration_risk') == 'HIGH')
        lines.append(f"   ⚠️ {len(alts)} potential alteration(s) detected — {high} classified as HIGH RISK.")
        for a in alts[:2]:
            lines.append(f"   • Changed: \"{a.get('doc1_clause','')[:60]}...\" → \"{a.get('doc2_clause','')[:60]}...\"")
    else:
        lines.append("   ✓ No suspicious alterations detected in clause content.")

    # Signature
    if sa:
        vr = sa.get('verification', {})
        sv = vr.get('verdict', 'UNKNOWN').replace('_', ' ').title()
        ss = round(vr.get('similarity_score', 0) * 100, 1)
        lines.append(f"\n✍️ SIGNATURE ANALYSIS: Verdict is {sv} with {ss}% similarity score.")
        lines.append(f"   {'✓ Signature appears genuine.' if vr.get('is_genuine') else '⚠️ Signature shows signs of forgery or mismatch.'}")
    else:
        lines.append("\n✍️ SIGNATURE ANALYSIS: Not performed (no signature images uploaded).")

    # NER
    if ner_comp:
        party_info = ner_comp.get('parties', {})
        date_info  = ner_comp.get('dates', {})
        amt_info   = ner_comp.get('amounts', {})
        lines.append("\n🔍 ENTITY COMPARISON:")
        if party_info.get('only_in_doc1') or party_info.get('only_in_doc2'):
            lines.append(f"   ⚠️ Party name discrepancies found between documents.")
        else:
            lines.append(f"   ✓ Party names are consistent across documents.")
        if amt_info.get('only_in_doc1') or amt_info.get('only_in_doc2'):
            lines.append(f"   ⚠️ Financial amount discrepancies found.")
        if date_info.get('only_in_doc1') or date_info.get('only_in_doc2'):
            lines.append(f"   ⚠️ Date discrepancies found between documents.")

    # Final recommendation
    lines.append(f"\n📋 RECOMMENDATION: {comp.get('recommendation', 'Review required.')}")
    lines.append(f"\n⚖️ RISK LEVEL: {risk}")

    return '\n'.join(lines)
