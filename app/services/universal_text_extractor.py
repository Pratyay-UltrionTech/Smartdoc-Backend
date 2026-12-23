"""Multi-format text extraction for Universal Document Intelligence.

Strategies:
- PDF / images → Azure Document Intelligence (preferred), PyMuPDF fallback for PDF
- DOCX → python-docx
- TXT → direct decode
- CSV → pandas
- XLSX → pandas / openpyxl
"""

from __future__ import annotations

import csv
import io
import logging
import re
from typing import Any

import fitz
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.core.credentials import AzureKeyCredential
from docx import Document

from app.config import Settings

logger = logging.getLogger(__name__)

# Cap text sent downstream to keep GPT prompts bounded.
MAX_RAW_TEXT_CHARS = 120_000

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg"})
PDF_EXTENSIONS = frozenset({".pdf"})


def _normalize_text(text: str) -> str:
    cleaned = text.replace("\x00", " ")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _word_count(text: str) -> int:
    return len(text.split()) if text else 0


def _truncate(text: str, limit: int = MAX_RAW_TEXT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n\n[... truncated for length ...]"


class UniversalTextExtractor:
    """Extract raw text from supported document formats."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._di_client: DocumentIntelligenceClient | None = None

    @property
    def di_client(self) -> DocumentIntelligenceClient:
        if self._di_client is None:
            self._di_client = DocumentIntelligenceClient(
                endpoint=self.settings.azure_ocr_endpoint,
                credential=AzureKeyCredential(self.settings.azure_ocr_key),
            )
        return self._di_client

    def extract(self, *, filename: str, extension: str, data: bytes) -> dict[str, Any]:
        """Return ``{raw_text, page_count, word_count, ocr_confidence}``."""
        extension = extension.lower()
        try:
            if extension in PDF_EXTENSIONS:
                result = self._extract_pdf(data)
            elif extension in IMAGE_EXTENSIONS:
                result = self._extract_image(data)
            elif extension == ".docx":
                result = self._extract_docx(data)
            elif extension == ".txt":
                result = self._extract_txt(data)
            elif extension == ".csv":
                result = self._extract_csv(data)
            elif extension == ".xlsx":
                result = self._extract_xlsx(data)
            else:
                raise ValueError(f"Unsupported extension for text extraction: {extension}")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Text extraction failed for %s: %s", filename, exc)
            return {
                "raw_text": "",
                "page_count": 0,
                "word_count": 0,
                "ocr_confidence": 0.0,
                "error": str(exc),
            }

        raw_text = _truncate(_normalize_text(str(result.get("raw_text") or "")))
        page_count = int(result.get("page_count") or 0)
        ocr_confidence = float(result.get("ocr_confidence") or 0.0)
        return {
            "raw_text": raw_text,
            "page_count": page_count,
            "word_count": _word_count(raw_text),
            "ocr_confidence": max(0.0, min(100.0, round(ocr_confidence, 2))),
        }

    def _analyze_with_document_intelligence(self, data: bytes) -> dict[str, Any]:
        poller = self.di_client.begin_analyze_document(
            model_id="prebuilt-layout",
            body=io.BytesIO(data),
            content_type="application/octet-stream",
        )
        result = poller.result()
        text = (result.content or "").strip()
        pages = list(result.pages or [])
        confidences: list[float] = []
        for page in pages:
            for word in page.words or []:
                if getattr(word, "confidence", None) is not None:
                    confidences.append(float(word.confidence) * 100.0)
        if not text:
            parts: list[str] = []
            for page in pages:
                line_parts = [line.content for line in (page.lines or []) if line.content]
                if line_parts:
                    parts.append("\n".join(line_parts))
            text = "\n\n".join(parts).strip()

        avg_confidence = (
            sum(confidences) / len(confidences) if confidences else 85.0 if text else 0.0
        )
        return {
            "raw_text": text,
            "page_count": len(pages) or (1 if text else 0),
            "ocr_confidence": avg_confidence,
        }

    def _extract_pdf_pymupdf(self, data: bytes) -> dict[str, Any]:
        parts: list[str] = []
        with fitz.open(stream=data, filetype="pdf") as pdf:
            page_count = pdf.page_count
            for page in pdf:
                text = page.get_text("text") or ""
                if text.strip():
                    parts.append(text)
        text = "\n\n".join(parts).strip()
        return {
            "raw_text": text,
            "page_count": page_count,
            # Native text layer is usually reliable when present.
            "ocr_confidence": 75.0 if text else 0.0,
        }

    def _extract_pdf(self, data: bytes) -> dict[str, Any]:
        try:
            di_result = self._analyze_with_document_intelligence(data)
            if di_result.get("raw_text"):
                return di_result
            logger.warning("Azure DI returned empty text for PDF; falling back to PyMuPDF")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Azure DI failed for PDF (%s); falling back to PyMuPDF", exc)

        return self._extract_pdf_pymupdf(data)

    def _extract_image(self, data: bytes) -> dict[str, Any]:
        return self._analyze_with_document_intelligence(data)

    def _extract_docx(self, data: bytes) -> dict[str, Any]:
        document = Document(io.BytesIO(data))
        parts = [p.text.strip() for p in document.paragraphs if p.text and p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        text = "\n".join(parts).strip()
        return {
            "raw_text": text,
            "page_count": 1,
            "ocr_confidence": 95.0 if text else 0.0,
        }

    def _extract_txt(self, data: bytes) -> dict[str, Any]:
        text = data.decode("utf-8", errors="ignore").strip()
        return {
            "raw_text": text,
            "page_count": 1 if text else 0,
            "ocr_confidence": 100.0 if text else 0.0,
        }

    def _extract_csv(self, data: bytes) -> dict[str, Any]:
        try:
            import pandas as pd

            frame = pd.read_csv(io.BytesIO(data))
            text = frame.to_csv(index=False)
            return {
                "raw_text": text,
                "page_count": 1,
                "ocr_confidence": 98.0 if text.strip() else 0.0,
            }
        except Exception:  # noqa: BLE001
            decoded = data.decode("utf-8", errors="ignore")
            reader = csv.reader(io.StringIO(decoded))
            lines = [", ".join(row) for row in reader]
            text = "\n".join(lines).strip()
            return {
                "raw_text": text,
                "page_count": 1 if text else 0,
                "ocr_confidence": 90.0 if text else 0.0,
            }

    def _extract_xlsx(self, data: bytes) -> dict[str, Any]:
        try:
            import pandas as pd

            sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, engine="openpyxl")
            parts: list[str] = []
            for name, frame in sheets.items():
                parts.append(f"## Sheet: {name}")
                parts.append(frame.to_csv(index=False))
            text = "\n\n".join(parts).strip()
            return {
                "raw_text": text,
                "page_count": len(sheets) or 0,
                "ocr_confidence": 98.0 if text else 0.0,
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning("pandas xlsx read failed (%s); trying openpyxl", exc)
            from openpyxl import load_workbook

            workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
            parts = []
            for sheet in workbook.worksheets:
                parts.append(f"## Sheet: {sheet.title}")
                for row in sheet.iter_rows(values_only=True):
                    cells = ["" if cell is None else str(cell) for cell in row]
                    if any(cell.strip() for cell in cells):
                        parts.append(", ".join(cells))
            text = "\n".join(parts).strip()
            return {
                "raw_text": text,
                "page_count": len(workbook.worksheets),
                "ocr_confidence": 95.0 if text else 0.0,
            }
