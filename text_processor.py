"""
Text Processing Module
Handles document ingestion, OCR, text extraction, and preprocessing.
"""

import os
import re
import io
import logging
from pathlib import Path

import numpy as np
from PIL import Image
import cv2

# PDF text extraction
try:
    from pdfminer.high_level import extract_text as pdf_extract_text
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

# DOCX support
try:
    from docx import Document as DocxDocument
    DOCX_SUPPORT = True
except ImportError:
    DOCX_SUPPORT = False

# OCR support
try:
    import pytesseract
    OCR_SUPPORT = True
except ImportError:
    OCR_SUPPORT = False

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Handles extraction and preprocessing of text from various document formats."""

    SUPPORTED_EXTENSIONS = {'.pdf', '.docx', '.txt', '.png', '.jpg', '.jpeg', '.tiff', '.bmp'}

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)

    def extract_text(self, file_path: str) -> dict:
        """
        Extract text from a document file.
        Returns dict with 'text', 'segments', 'metadata'.
        """
        path = Path(file_path)
        ext = path.suffix.lower()
        result = {
            'text': '',
            'segments': [],
            'metadata': {'filename': path.name, 'format': ext},
            'error': None
        }

        try:
            if ext == '.pdf':
                result['text'] = self._extract_from_pdf(file_path)
            elif ext == '.docx':
                result['text'] = self._extract_from_docx(file_path)
            elif ext == '.txt':
                result['text'] = self._extract_from_txt(file_path)
            elif ext in {'.png', '.jpg', '.jpeg', '.tiff', '.bmp'}:
                result['text'] = self._extract_from_image(file_path)
            else:
                result['error'] = f"Unsupported file format: {ext}"
                return result

            # Segment the text
            result['segments'] = self._segment_text(result['text'])
            result['metadata']['word_count'] = len(result['text'].split())
            result['metadata']['segment_count'] = len(result['segments'])

        except Exception as e:
            result['error'] = str(e)
            self.logger.error(f"Error extracting text from {file_path}: {e}")

        return result

    def _extract_from_pdf(self, file_path: str) -> str:
        if PDF_SUPPORT:
            text = pdf_extract_text(file_path)
            return text or ""
        else:
            # Fallback: try reading raw bytes for simple PDFs
            try:
                with open(file_path, 'rb') as f:
                    content = f.read()
                # Extract readable text between stream markers
                text_parts = re.findall(rb'BT.*?ET', content, re.DOTALL)
                extracted = []
                for part in text_parts:
                    readable = re.findall(rb'\(([^)]+)\)', part)
                    for r in readable:
                        try:
                            extracted.append(r.decode('latin-1'))
                        except:
                            pass
                return ' '.join(extracted) if extracted else "PDF text extraction requires pdfminer.six"
            except Exception:
                return ""

    def _extract_from_docx(self, file_path: str) -> str:
        if DOCX_SUPPORT:
            doc = DocxDocument(file_path)
            paragraphs = [para.text.strip() for para in doc.paragraphs if para.text.strip()]
            return '\n'.join(paragraphs)
        return ""

    def _extract_from_txt(self, file_path: str) -> str:
        with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
            return f.read()

    def _extract_from_image(self, file_path: str) -> str:
        if OCR_SUPPORT:
            image = Image.open(file_path)
            text = pytesseract.image_to_string(image)
            return text
        else:
            return "OCR requires pytesseract and Tesseract engine"

    def _segment_text(self, text: str) -> list:
        """Split text into logical segments (clauses/paragraphs)."""
        if not text:
            return []

        # Split by paragraph markers
        paragraphs = re.split(r'\n{2,}', text)
        segments = []

        for para in paragraphs:
            para = para.strip()
            if len(para) < 20:  # Skip very short segments
                continue

            # Further split long paragraphs by sentence
            sentences = re.split(r'(?<=[.!?])\s+', para)
            if len(sentences) > 5:
                # Group sentences into clauses of ~3 sentences
                for i in range(0, len(sentences), 3):
                    chunk = ' '.join(sentences[i:i+3]).strip()
                    if len(chunk) > 20:
                        segments.append(chunk)
            else:
                segments.append(para)

        return segments

    def preprocess_text(self, text: str) -> str:
        """Clean and normalize text for comparison."""
        # Lowercase
        text = text.lower()
        # Remove special characters except periods and commas
        text = re.sub(r'[^\w\s.,;:()\-]', ' ', text)
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def extract_signature_regions(self, file_path: str) -> list:
        """
        Extract potential signature regions from a document image.
        Returns list of numpy arrays (image crops).
        """
        regions = []
        ext = Path(file_path).suffix.lower()

        try:
            if ext in {'.png', '.jpg', '.jpeg', '.tiff', '.bmp'}:
                img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
            elif ext == '.pdf':
                # For PDF, we'd normally convert pages to images
                # Here we return empty since we can't render PDF without poppler
                return []
            else:
                return []

            if img is None:
                return []

            # Find signature-like regions using contour detection
            # Typically signatures are in the lower portion of documents
            h, w = img.shape
            bottom_region = img[int(h * 0.6):, :]  # Bottom 40%

            # Threshold to find dark regions
            _, binary = cv2.threshold(bottom_region, 127, 255, cv2.THRESH_BINARY_INV)

            # Find contours
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                x, y, cw, ch = cv2.boundingRect(cnt)
                # Filter by size - signatures are typically medium-sized regions
                if 50 < cw < 400 and 20 < ch < 150:
                    # Extract the region with some padding
                    pad = 10
                    y_start = max(0, y - pad) + int(h * 0.6)
                    y_end = min(h, y + ch + pad + int(h * 0.6))
                    x_start = max(0, x - pad)
                    x_end = min(w, x + cw + pad)
                    region = img[y_start:y_end, x_start:x_end]
                    if region.size > 0:
                        regions.append(region)

            # If no regions found, return the bottom strip as a fallback
            if not regions and bottom_region.size > 0:
                regions.append(bottom_region)

        except Exception as e:
            self.logger.error(f"Error extracting signature regions: {e}")

        return regions
