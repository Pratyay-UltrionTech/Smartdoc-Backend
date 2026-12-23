"""Isolated PII / PHI detection and masking via Microsoft Presidio.

Independent of Document Intelligence, Universal Document Intelligence,
Q&A, Compare, and Analytics pipelines. Does not touch MongoDB or Azure.
"""

from __future__ import annotations

import base64
import io
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import fitz
from docx import Document
from fastapi import HTTPException
from presidio_analyzer import AnalyzerEngine, RecognizerResult
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".docx", ".txt"})
MAX_UPLOAD_BYTES = 40 * 1024 * 1024

CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain; charset=utf-8",
}

# Form / document labels that spaCy sometimes tags as PERSON/LOCATION.
_FIELD_LABELS = frozenset(
    {
        "primary insured",
        "secondary insured",
        "co insured",
        "co-insured",
        "owner",
        "owner name",
        "nominee",
        "nominee name",
        "insured",
        "insured name",
        "policyholder",
        "policy holder",
        "policyholder name",
        "policy holder name",
        "policyholder address",
        "policy holder address",
        "registered office",
        "provider",
        "provider name",
        "company name",
        "date of issue",
        "issue date",
        "expiration date",
        "expiry date",
        "policy number",
        "premium amount",
        "address",
        "name",
        "full name",
        "phone",
        "phone number",
        "email",
        "email address",
        "location",
        "city",
        "state",
        "country",
        "pin",
        "pincode",
        "zip",
        "zip code",
    }
)

# Leading "Label:" / "Label -" prefixes accidentally pulled into entity spans.
_LABEL_PREFIX_RE = re.compile(
    r"(?is)^(?:%s)\s*[:.\-–—]\s+"
    % "|".join(re.escape(label) for label in sorted(_FIELD_LABELS, key=len, reverse=True))
)

_GENERIC_LABEL_PREFIX_RE = re.compile(r"(?s)^([A-Za-z][A-Za-z0-9 /&'’-]{0,40}?)\s*[:.\-–—]\s+")

# Minimum entity set required by the product.
TARGET_ENTITY_TYPES = (
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "DATE_TIME",
    "LOCATION",
    "US_SSN",
)

_MASK_OPERATORS: dict[str, OperatorConfig] = {
    entity: OperatorConfig("replace", {"new_value": f"<{entity}>"})
    for entity in TARGET_ENTITY_TYPES
}
_MASK_OPERATORS["DEFAULT"] = OperatorConfig("replace", {"new_value": "<REDACTED>"})


class PiiDetectorError(Exception):
    """Domain error for PII detection failures."""


def _normalize_text(text: str) -> str:
    cleaned = text.replace("\x00", " ")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def validate_pii_file(*, filename: str | None, size: int) -> str:
    """Validate filename/extension and size. Returns lowercase extension."""
    if not filename or not filename.strip():
        raise HTTPException(status_code=400, detail="Filename is required.")
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{extension}'. Allowed: PDF, DOCX, TXT.",
        )
    if size <= 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if size > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"File exceeds maximum size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )
    return extension


def extract_text(*, filename: str, extension: str, data: bytes) -> str:
    """Extract plain text from PDF / DOCX / TXT without Azure services."""
    extension = extension.lower()
    try:
        if extension == ".pdf":
            text = _extract_pdf(data)
        elif extension == ".docx":
            text = _extract_docx(data)
        elif extension == ".txt":
            text = _extract_txt(data)
        else:
            raise PiiDetectorError(f"Unsupported extension: {extension}")
    except PiiDetectorError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Text extraction failed for %s", filename)
        raise PiiDetectorError(f"Failed to extract text from {filename}: {exc}") from exc

    normalized = _normalize_text(text)
    if not normalized:
        raise PiiDetectorError(
            "No extractable text found in the document. "
            "Scanned PDFs without a text layer are not supported in this module."
        )
    return normalized


def _extract_pdf(data: bytes) -> str:
    parts: list[str] = []
    with fitz.open(stream=data, filetype="pdf") as pdf:
        if pdf.page_count == 0:
            return ""
        for page in pdf:
            page_text = page.get_text("text") or ""
            if page_text.strip():
                parts.append(page_text)
    return "\n\n".join(parts)


def _extract_docx(data: bytes) -> str:
    document = Document(io.BytesIO(data))
    parts = [p.text.strip() for p in document.paragraphs if p.text and p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text and cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def _extract_txt(data: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


@lru_cache(maxsize=1)
def _get_analyzer() -> AnalyzerEngine:
    """Lazy-load Presidio analyzer with spaCy English model."""
    try:
        from presidio_analyzer.nlp_engine import NlpEngineProvider

        # Prefer the lighter model for local/dev; fall back to lg if present.
        for model_name in ("en_core_web_sm", "en_core_web_lg", "en_core_web_md"):
            try:
                provider = NlpEngineProvider(
                    nlp_configuration={
                        "nlp_engine_name": "spacy",
                        "models": [{"lang_code": "en", "model_name": model_name}],
                    }
                )
                nlp_engine = provider.create_engine()
                logger.info("Presidio NLP engine loaded with model %s", model_name)
                return AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
            except OSError:
                continue
        raise OSError("No spaCy English model found")
    except OSError as exc:
        raise PiiDetectorError(
            "Presidio NLP model is not available. "
            "Install with: python -m spacy download en_core_web_sm"
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise PiiDetectorError(f"Failed to initialize Presidio analyzer: {exc}") from exc


@lru_cache(maxsize=1)
def _get_anonymizer() -> AnonymizerEngine:
    return AnonymizerEngine()


def _normalize_label_key(value: str) -> str:
    cleaned = value.strip().lower()
    cleaned = cleaned.replace("–", "-").replace("—", "-")
    cleaned = re.sub(r"[:.\-]+$", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _is_field_label(text: str) -> bool:
    """True when the span is a form label, not a real PII value."""
    key = _normalize_label_key(text)
    if not key:
        return True
    if key in _FIELD_LABELS:
        return True
    if key.endswith(":") or key.endswith("-"):
        return True
    # Single token ending with colon was already stripped; bare label tokens.
    if len(key.split()) <= 3 and key in _FIELD_LABELS:
        return True
    return False


def _trim_leading_label(snippet: str) -> tuple[str, int]:
    """Remove leading 'Field Label:' from an entity span. Returns (text, offset)."""
    if not snippet:
        return snippet, 0
    match = _LABEL_PREFIX_RE.match(snippet)
    if match:
        return snippet[match.end() :], match.end()
    generic = _GENERIC_LABEL_PREFIX_RE.match(snippet)
    if generic and _normalize_label_key(generic.group(1)) in _FIELD_LABELS:
        return snippet[generic.end() :], generic.end()
    return snippet, 0


def _clamp_entity_snippet(snippet: str) -> tuple[str, int]:
    """
    Keep only the PII value inside a Presidio span.

    Drops leading form labels and anything that crosses into the next
    labeled field (common when extraction joins 'John Doe\\nOwner Name:').
    """
    trimmed, offset = _trim_leading_label(snippet)
    if not trimmed.strip():
        return "", offset

    # Do not let spans cross into the next field line.
    if "\n" in trimmed:
        first_line, _, remainder = trimmed.partition("\n")
        rem = remainder.lstrip()
        first_token = rem.split()[0].rstrip(":.-–—") if rem.split() else ""
        rem_label = rem.split(":", 1)[0] if ":" in rem else first_token
        if (
            _LABEL_PREFIX_RE.match(rem)
            or _is_field_label(first_token)
            or _is_field_label(rem_label)
            or _normalize_label_key(first_token) in {label.split()[0] for label in _FIELD_LABELS}
        ):
            trimmed = first_line

    # Drop trailing bare label tokens accidentally glued onto values.
    parts = trimmed.split()
    while len(parts) > 1 and _is_field_label(parts[-1]):
        parts.pop()
    clamped = " ".join(parts).strip() if parts else trimmed.strip()

    if not clamped:
        return "", offset

    relative = snippet.find(clamped, offset)
    if relative < 0:
        relative = snippet.find(clamped)
    if relative < 0:
        return "", offset
    return clamped, relative


def _refine_analyzer_results(text: str, results: list[Any]) -> list[RecognizerResult]:
    """Drop label-only hits and shrink spans that swallowed field names."""
    refined: list[RecognizerResult] = []
    for result in results:
        start = int(result.start)
        end = int(result.end)
        if start < 0 or end > len(text) or start >= end:
            continue
        snippet = text[start:end]
        clamped, relative = _clamp_entity_snippet(snippet)
        if not clamped or _is_field_label(clamped):
            continue
        new_start = start + relative
        new_end = new_start + len(clamped)
        if new_start >= new_end or new_end > len(text):
            continue
        if text[new_start:new_end] != clamped:
            continue
        refined.append(
            RecognizerResult(
                entity_type=str(result.entity_type),
                start=new_start,
                end=new_end,
                score=float(result.score),
            )
        )
    return refined


def _is_pdf_label_word(word: str) -> bool:
    token = (word or "").strip()
    if not token:
        return True
    if token.endswith(":"):
        return True
    return _is_field_label(token)


def detect_and_mask(text: str) -> dict[str, Any]:
    """Run Presidio analyze + anonymize. Returns original, masked, entities."""
    analyzer = _get_analyzer()
    anonymizer = _get_anonymizer()

    try:
        results = analyzer.analyze(
            text=text,
            language="en",
            entities=list(TARGET_ENTITY_TYPES),
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Presidio analyze failed")
        raise PiiDetectorError(f"PII/PHI detection failed: {exc}") from exc

    # Prefer higher confidence, then longer spans, then earlier offsets.
    results = sorted(
        results,
        key=lambda r: (-float(r.score), -(r.end - r.start), r.start),
    )

    # Drop overlapping lower-score / nested spans so masking stays coherent.
    filtered = []
    occupied: list[tuple[int, int]] = []
    for result in results:
        start = int(result.start)
        end = int(result.end)
        if start < 0 or end > len(text) or start >= end:
            continue
        if any(not (end <= occupied_start or start >= occupied_end) for occupied_start, occupied_end in occupied):
            continue
        occupied.append((start, end))
        filtered.append(result)

    refined = _refine_analyzer_results(text, filtered)

    entities: list[dict[str, Any]] = []
    for result in refined:
        start = int(result.start)
        end = int(result.end)
        entities.append(
            {
                "entity_type": str(result.entity_type),
                "text": text[start:end],
                "start": start,
                "end": end,
                "confidence": round(float(result.score), 4),
            }
        )

    try:
        anonymized = anonymizer.anonymize(
            text=text,
            analyzer_results=refined,
            operators=_MASK_OPERATORS,
        )
        masked_text = anonymized.text
    except Exception as exc:  # noqa: BLE001
        logger.exception("Presidio anonymize failed")
        raise PiiDetectorError(f"Text masking failed: {exc}") from exc

    return {
        "success": True,
        "original_text": text,
        "masked_text": masked_text,
        "entities": sorted(entities, key=lambda item: (item["start"], item["end"])),
    }


def _unique_replacements(entities: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Map entity surface forms to mask labels, longest match first."""
    ordered = sorted(
        entities,
        key=lambda item: (-(int(item.get("end", 0)) - int(item.get("start", 0))), int(item.get("start", 0))),
    )
    seen: set[str] = set()
    replacements: list[tuple[str, str]] = []
    for entity in ordered:
        text = str(entity.get("text") or "").strip()
        if not text or text in seen or _is_field_label(text):
            continue
        seen.add(text)
        entity_type = str(entity.get("entity_type") or "REDACTED")
        replacements.append((text, f"<{entity_type}>"))
    return replacements


def _iter_pdf_value_rects(page: Any, original: str) -> list[Any]:
    """Locate value-only rects for an entity, skipping label words."""
    tokens = [token for token in re.split(r"\s+", original.strip()) if token]
    if not tokens:
        return []

    words = page.get_text("words") or []
    if not words:
        # Fallback when word extraction fails.
        try:
            return list(page.search_for(original) or [])
        except Exception:  # noqa: BLE001
            return []

    rects: list[Any] = []
    token_count = len(tokens)
    for index in range(0, len(words) - token_count + 1):
        window = words[index : index + token_count]
        matched = True
        for token, word in zip(tokens, window):
            pdf_word = str(word[4] or "")
            if _is_pdf_label_word(pdf_word):
                matched = False
                break
            if pdf_word.strip().lower().rstrip(".,;:") != token.strip().lower().rstrip(".,;:"):
                matched = False
                break
        if not matched:
            continue
        rect = fitz.Rect(window[0][0], window[0][1], window[0][2], window[0][3])
        for word in window[1:]:
            rect |= fitz.Rect(word[0], word[1], word[2], word[3])
        rects.append(rect)

    if rects:
        return rects

    # Fallback: search_for, but drop hits that sit on a label token line prefix.
    try:
        return list(page.search_for(original) or [])
    except Exception:  # noqa: BLE001
        return []


def _mask_pdf(data: bytes, entities: list[dict[str, Any]]) -> bytes:
    replacements = _unique_replacements(entities)
    with fitz.open(stream=data, filetype="pdf") as pdf:
        for page in pdf:
            for original, label in replacements:
                for rect in _iter_pdf_value_rects(page, original):
                    if rect.width < 2 or rect.height < 2:
                        continue
                    fontsize = max(6, min(10, float(rect.height) * 0.65))
                    # Skip overlay text when the box is too small for the tag.
                    overlay = label if rect.width >= max(28, len(label) * fontsize * 0.42) else ""
                    page.add_redact_annot(
                        rect,
                        text=overlay,
                        fill=(0.88, 0.92, 0.91),
                        text_color=(0.05, 0.35, 0.32),
                        fontsize=fontsize,
                    )
            page.apply_redactions(images=0)
        return pdf.tobytes(deflate=True, garbage=3)


def _replace_paragraph_text(paragraph: Any, replacements: list[tuple[str, str]]) -> None:
    original = paragraph.text or ""
    if not original:
        return
    updated = original
    for old, new in replacements:
        if old and old in updated:
            updated = updated.replace(old, new)
    if updated == original:
        return
    if paragraph.runs:
        paragraph.runs[0].text = updated
        for run in paragraph.runs[1:]:
            run.text = ""
    else:
        paragraph.add_run(updated)


def _mask_docx(data: bytes, entities: list[dict[str, Any]]) -> bytes:
    replacements = _unique_replacements(entities)
    document = Document(io.BytesIO(data))
    for paragraph in document.paragraphs:
        _replace_paragraph_text(paragraph, replacements)
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    _replace_paragraph_text(paragraph, replacements)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _mask_txt(masked_text: str) -> bytes:
    return (masked_text or "").encode("utf-8")


def build_masked_file(
    *,
    filename: str,
    extension: str,
    data: bytes,
    entities: list[dict[str, Any]],
    masked_text: str,
) -> dict[str, str]:
    """Produce a downloadable masked document matching the upload format."""
    extension = extension.lower()
    stem = Path(filename).stem or "document"
    masked_filename = f"{stem}.masked{extension}"

    try:
        if extension == ".pdf":
            masked_bytes = _mask_pdf(data, entities)
        elif extension == ".docx":
            masked_bytes = _mask_docx(data, entities)
        elif extension == ".txt":
            masked_bytes = _mask_txt(masked_text)
        else:
            raise PiiDetectorError(f"Unsupported extension for masking: {extension}")
    except PiiDetectorError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to build masked document for %s", filename)
        raise PiiDetectorError(f"Failed to build masked document: {exc}") from exc

    return {
        "file_extension": extension,
        "masked_filename": masked_filename,
        "masked_content_type": CONTENT_TYPES.get(extension, "application/octet-stream"),
        "masked_file_base64": base64.b64encode(masked_bytes).decode("ascii"),
    }


def analyze_document(*, filename: str, data: bytes) -> dict[str, Any]:
    """Full pipeline: validate → extract → detect → mask → build masked file."""
    extension = validate_pii_file(filename=filename, size=len(data))
    original_text = extract_text(filename=filename, extension=extension, data=data)
    result = detect_and_mask(original_text)
    masked_file = build_masked_file(
        filename=filename,
        extension=extension,
        data=data,
        entities=list(result.get("entities") or []),
        masked_text=str(result.get("masked_text") or ""),
    )
    result.update(masked_file)
    return result
