"""
Text Similarity Module
Computes semantic similarity between legal documents using TF-IDF + cosine similarity.
Falls back gracefully when advanced models are unavailable.
"""

import re
import logging
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from difflib import SequenceMatcher

logger = logging.getLogger(__name__)

# Legal-domain stopwords to preserve important legal terms
LEGAL_STOP_WORDS = [
    'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
    'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
    'could', 'should', 'may', 'might', 'must', 'shall', 'can', 'need',
    'that', 'this', 'these', 'those', 'it', 'its', 'he', 'she', 'they',
    'we', 'you', 'i', 'my', 'your', 'his', 'her', 'their', 'our'
]


class TextSimilarityEngine:
    """
    Computes textual similarity between legal documents.
    Uses TF-IDF vectorization with cosine similarity for semantic matching.
    """

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 3),          # Unigrams, bigrams, trigrams
            min_df=1,
            max_df=0.95,
            stop_words=LEGAL_STOP_WORDS,
            analyzer='word',
        )
        self.logger = logging.getLogger(self.__class__.__name__)

    def compute_document_similarity(self, text1: str, text2: str) -> dict:
        """
        Compute overall similarity between two documents.
        Returns similarity score and analysis details.
        """
        if not text1 or not text2:
            return {'score': 0.0, 'error': 'Empty document(s)'}

        try:
            # Preprocess
            clean1 = self._preprocess(text1)
            clean2 = self._preprocess(text2)

            # TF-IDF cosine similarity
            tfidf_score = self._tfidf_cosine(clean1, clean2)

            # Sequence matching (structural similarity)
            seq_score = self._sequence_match(clean1, clean2)

            # Keyword overlap score
            keyword_score = self._keyword_overlap(clean1, clean2)

            # Weighted final score
            final_score = (
                tfidf_score * 0.55 +
                seq_score * 0.25 +
                keyword_score * 0.20
            )

            return {
                'score': round(float(final_score), 4),
                'tfidf_similarity': round(float(tfidf_score), 4),
                'sequence_similarity': round(float(seq_score), 4),
                'keyword_overlap': round(float(keyword_score), 4),
                'verdict': self._get_verdict(final_score)
            }

        except Exception as e:
            self.logger.error(f"Error computing similarity: {e}")
            return {'score': 0.0, 'error': str(e)}

    def compare_segments(self, segments1: list, segments2: list) -> dict:
        """
        Compare document segments pairwise to find matching/mismatched clauses.
        Returns detailed clause-level analysis.
        """
        if not segments1 or not segments2:
            return {'matches': [], 'mismatches': [], 'summary': {}}

        matches = []
        mismatches = []
        high_similarity_pairs = []

        try:
            # Compare each segment in doc1 against all in doc2
            for i, seg1 in enumerate(segments1[:20]):  # Limit to first 20 segments
                best_score = 0.0
                best_match_idx = -1

                for j, seg2 in enumerate(segments2[:20]):
                    if len(seg1) < 30 or len(seg2) < 30:
                        continue
                    score = self._quick_similarity(seg1, seg2)
                    if score > best_score:
                        best_score = score
                        best_match_idx = j

                segment_result = {
                    'doc1_segment': i + 1,
                    'doc1_text': seg1[:200] + ('...' if len(seg1) > 200 else ''),
                    'best_match_segment': best_match_idx + 1 if best_match_idx >= 0 else None,
                    'best_match_text': (segments2[best_match_idx][:200] + ('...' if len(segments2[best_match_idx]) > 200 else '')) if best_match_idx >= 0 else None,
                    'similarity_score': round(float(best_score), 4),
                    'status': self._segment_status(best_score)
                }

                if best_score >= 0.7:
                    matches.append(segment_result)
                    if best_score >= 0.85:
                        high_similarity_pairs.append(segment_result)
                elif best_score >= 0.3:
                    segment_result['status'] = 'PARTIALLY_MATCHING'
                    mismatches.append(segment_result)
                else:
                    segment_result['status'] = 'NOT_FOUND'
                    mismatches.append(segment_result)

        except Exception as e:
            self.logger.error(f"Error in segment comparison: {e}")

        return {
            'matches': matches,
            'mismatches': mismatches,
            'high_similarity_pairs': high_similarity_pairs,
            'summary': {
                'total_segments_doc1': len(segments1),
                'total_segments_doc2': len(segments2),
                'matching_segments': len(matches),
                'mismatched_segments': len(mismatches),
                'match_rate': round(len(matches) / max(len(segments1[:20]), 1), 4)
            }
        }

    def detect_alterations(self, text1: str, text2: str) -> list:
        """
        Detect potentially altered clauses between two documents.
        Returns list of suspicious changes.
        """
        alterations = []
        try:
            segs1 = self._split_into_clauses(text1)
            segs2 = self._split_into_clauses(text2)

            for seg1 in segs1[:15]:
                if len(seg1) < 40:
                    continue
                for seg2 in segs2[:15]:
                    if len(seg2) < 40:
                        continue
                    # Check for "nearly identical but slightly different" pattern
                    seq_sim = self._sequence_match(seg1, seg2)
                    tfidf_sim = self._quick_similarity(seg1, seg2)

                    # High sequence match but different meaning = potential alteration
                    if 0.5 < seq_sim < 0.85 and tfidf_sim > 0.4:
                        alterations.append({
                            'doc1_clause': seg1[:150] + ('...' if len(seg1) > 150 else ''),
                            'doc2_clause': seg2[:150] + ('...' if len(seg2) > 150 else ''),
                            'sequence_similarity': round(seq_sim, 3),
                            'semantic_similarity': round(tfidf_sim, 3),
                            'alteration_risk': 'HIGH' if seq_sim > 0.7 else 'MEDIUM'
                        })
        except Exception as e:
            self.logger.error(f"Error detecting alterations: {e}")

        return alterations[:10]  # Return top 10

    # ── Private helpers ──────────────────────────────────────────────────────

    def _preprocess(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def _tfidf_cosine(self, text1: str, text2: str) -> float:
        try:
            # Note: no max_df — with only 2 docs, max_df would remove all shared terms
            vec = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1,
                stop_words=LEGAL_STOP_WORDS,
                analyzer='word',
            )
            tfidf_matrix = vec.fit_transform([text1, text2])
            sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            return float(sim)
        except Exception:
            return 0.0

    def _sequence_match(self, text1: str, text2: str) -> float:
        # Sample for performance on long texts
        t1 = text1[:3000]
        t2 = text2[:3000]
        return SequenceMatcher(None, t1, t2).ratio()

    def _keyword_overlap(self, text1: str, text2: str) -> float:
        words1 = set(text1.split())
        words2 = set(text2.split())
        # Remove very short words
        words1 = {w for w in words1 if len(w) > 3}
        words2 = {w for w in words2 if len(w) > 3}
        if not words1 or not words2:
            return 0.0
        intersection = words1 & words2
        union = words1 | words2
        return len(intersection) / len(union)

    def _quick_similarity(self, text1: str, text2: str) -> float:
        """Fast similarity for segment comparison."""
        try:
            t1 = self._preprocess(text1)
            t2 = self._preprocess(text2)
            if not t1 or not t2:
                return 0.0
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words=LEGAL_STOP_WORDS)
            mat = vec.fit_transform([t1, t2])
            return float(cosine_similarity(mat[0:1], mat[1:2])[0][0])
        except Exception:
            return self._sequence_match(text1, text2)

    def _split_into_clauses(self, text: str) -> list:
        clauses = re.split(r'(?<=[.;])\s+', text)
        return [c.strip() for c in clauses if len(c.strip()) > 40]

    def _get_verdict(self, score: float) -> str:
        if score >= 0.85:
            return 'HIGHLY_SIMILAR'
        elif score >= 0.65:
            return 'SIMILAR'
        elif score >= 0.40:
            return 'PARTIALLY_SIMILAR'
        elif score >= 0.20:
            return 'LOW_SIMILARITY'
        else:
            return 'NOT_SIMILAR'

    def _segment_status(self, score: float) -> str:
        if score >= 0.85:
            return 'EXACT_MATCH'
        elif score >= 0.70:
            return 'NEAR_MATCH'
        else:
            return 'MISMATCH'
