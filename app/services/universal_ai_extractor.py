"""Azure OpenAI helpers for Universal Document Intelligence.

Provides document-type classification and dynamic structured extraction
with retries. Does not use insurance-specific field schemas.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from openai import AzureOpenAI

from app.config import Settings
from app.models.document_types import DocumentType

logger = logging.getLogger(__name__)

DOCUMENT_TYPE_VALUES = [item.value for item in DocumentType]

# Keep prompts within model context for large OCR dumps.
MAX_PROMPT_CHARS = 60_000

CLASSIFY_SYSTEM = (
    "You are a document classification expert. "
    "Classify the document into exactly one of the allowed types. "
    "Return JSON only."
)

EXTRACT_SYSTEM = (
    "You are a universal document intelligence extractor. "
    "Given document text and an optional document type, extract all meaningful "
    "information into a structured JSON object. "
    "Invent field names that best describe the content (snake_case). "
    "Include nested objects and arrays when appropriate "
    "(e.g. transactions, findings, line_items). "
    "Do NOT invent facts that are not supported by the text. "
    "Use null or omit fields that are unknown. "
    "Return JSON only."
)

ENRICH_SYSTEM = (
    "You specialize in OCR cleanup, handwriting/print detection, and entity extraction. "
    "Correct OCR mistakes, broken words, spacing, and line breaks while preserving meaning. "
    "Detect whether the source is HANDWRITTEN, PRINTED, or MIXED. "
    "Extract named entities with types and confidence. "
    "Return JSON only. Do not invent facts absent from the text."
)

SCRIPT_TYPES = ("HANDWRITTEN", "PRINTED", "MIXED")
ENTITY_TYPES = (
    "NAME",
    "ORGANIZATION",
    "DATE",
    "AMOUNT",
    "ACCOUNT_NUMBER",
    "ADDRESS",
    "PHONE",
    "EMAIL",
    "OTHER",
)


def _truncate_for_prompt(text: str, limit: int = MAX_PROMPT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head - 80
    return (
        text[:head]
        + "\n\n[... middle truncated for length ...]\n\n"
        + text[-tail:]
    )


def _parse_json_object(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        # Attempt to salvage JSON embedded in markdown fences.
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            try:
                parsed = json.loads(raw[start : end + 1])
            except json.JSONDecodeError:
                return {}
        else:
            return {}
    return parsed if isinstance(parsed, dict) else {}


def _clamp_confidence(value: Any, default: float = 0.0) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = default
    if score <= 1.0 and score > 0:
        score *= 100.0
    return max(0.0, min(100.0, round(score, 2)))


class UniversalAIExtractor:
    """Azure OpenAI classification and dynamic field extraction."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = AzureOpenAI(
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_api_version,
            azure_endpoint=settings.azure_openai_endpoint,
        )

    def _chat_json(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        retries: int = 3,
    ) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.settings.azure_gpt_deployment,
                    temperature=temperature,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                )
                raw = response.choices[0].message.content or "{}"
                return _parse_json_object(raw)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                wait = min(2 ** attempt, 8)
                logger.warning(
                    "Azure OpenAI call failed (attempt %s/%s): %s; retrying in %ss",
                    attempt,
                    retries,
                    exc,
                    wait,
                )
                time.sleep(wait)
        logger.error("Azure OpenAI call exhausted retries: %s", last_error)
        return {}

    def detect_document_type(
        self,
        *,
        filename: str,
        raw_text: str,
    ) -> dict[str, Any]:
        """Classify document type via Azure OpenAI.

        Returns ``{document_type, confidence, reasoning}``.
        """
        allowed = ", ".join(DOCUMENT_TYPE_VALUES)
        excerpt = _truncate_for_prompt(raw_text or "", 20_000)
        user_prompt = (
            f"Filename: {filename}\n\n"
            f"Allowed types: [{allowed}]\n\n"
            "Respond with JSON of the form:\n"
            "{\n"
            '  "document_type": "<ONE_OF_ALLOWED>",\n'
            '  "confidence": <0-100>,\n'
            '  "reasoning": "<short explanation>"\n'
            "}\n\n"
            f"Document text:\n{excerpt or '[empty]'}"
        )
        parsed = self._chat_json(system=CLASSIFY_SYSTEM, user=user_prompt)
        type_raw = str(parsed.get("document_type") or DocumentType.GENERIC_DOCUMENT.value)
        type_raw = type_raw.strip().upper().replace(" ", "_")
        try:
            document_type = DocumentType(type_raw)
        except ValueError:
            document_type = DocumentType.GENERIC_DOCUMENT

        return {
            "document_type": document_type,
            "confidence": _clamp_confidence(parsed.get("confidence"), default=50.0),
            "reasoning": str(parsed.get("reasoning") or "").strip() or None,
        }

    def extract_structured_data(
        self,
        *,
        filename: str,
        raw_text: str,
        document_type: DocumentType | None = None,
    ) -> dict[str, Any]:
        """Dynamically extract meaningful fields into JSON.

        Returns ``{structured_data, confidence}``.
        """
        type_hint = document_type.value if document_type else "UNKNOWN"
        excerpt = _truncate_for_prompt(raw_text or "")
        user_prompt = (
            f"Filename: {filename}\n"
            f"Suggested document type: {type_hint}\n\n"
            "Respond with JSON of the form:\n"
            "{\n"
            '  "confidence": <0-100 overall extraction confidence>,\n'
            '  "data": { ...dynamic fields decided by you... }\n'
            "}\n\n"
            "Guidelines:\n"
            "- Choose field names that fit the document (no fixed schema).\n"
            "- Prefer arrays of objects for repeated items "
            "(transactions, findings, line_items, entries).\n"
            "- Keep values faithful to the source text.\n"
            "- If the document is mostly empty, return an empty data object "
            "and low confidence.\n\n"
            f"Document text:\n{excerpt or '[empty]'}"
        )
        parsed = self._chat_json(system=EXTRACT_SYSTEM, user=user_prompt)

        structured: dict[str, Any]
        if isinstance(parsed.get("data"), dict):
            structured = parsed["data"]
        else:
            # Model may return fields at the top level.
            structured = {
                key: value
                for key, value in parsed.items()
                if key not in {"confidence", "document_type", "reasoning"}
            }

        confidence = _clamp_confidence(parsed.get("confidence"), default=60.0 if structured else 0.0)
        if not structured:
            confidence = min(confidence, 20.0)

        return {
            "structured_data": structured,
            "confidence": confidence,
        }

    def enrich_ocr_intelligence(
        self,
        *,
        filename: str,
        raw_text: str,
    ) -> dict[str, Any]:
        """Clean OCR text, detect script type, and extract entities in one call.

        Returns:
            ``{cleaned_text, script_type, script_confidence, entities}``
        """
        excerpt = _truncate_for_prompt(raw_text or "", 40_000)
        user_prompt = (
            f"Filename: {filename}\n\n"
            "Respond with JSON:\n"
            "{\n"
            '  "script_type": "HANDWRITTEN" | "PRINTED" | "MIXED",\n'
            '  "script_confidence": <0-100>,\n'
            '  "cleaned_text": "<readable corrected text>",\n'
            '  "entities": [\n'
            '    {"text": "...", "type": "NAME|ORGANIZATION|DATE|AMOUNT|'
            'ACCOUNT_NUMBER|ADDRESS|PHONE|EMAIL|OTHER", "confidence": <0-100>}\n'
            "  ]\n"
            "}\n\n"
            "Rules:\n"
            "- cleaned_text must stay faithful to the source; fix OCR noise only.\n"
            "- Prefer concise entity list (max 40).\n"
            "- If text is already clean digital print, script_type is usually PRINTED.\n\n"
            f"Raw OCR text:\n{excerpt or '[empty]'}"
        )
        parsed = self._chat_json(system=ENRICH_SYSTEM, user=user_prompt, temperature=0.1)

        script_raw = str(parsed.get("script_type") or "PRINTED").strip().upper()
        if script_raw not in SCRIPT_TYPES:
            script_raw = "PRINTED"

        cleaned = str(parsed.get("cleaned_text") or "").strip()
        if not cleaned:
            cleaned = (raw_text or "").strip()

        entities_raw = parsed.get("entities")
        entities: list[dict[str, Any]] = []
        if isinstance(entities_raw, list):
            for item in entities_raw[:40]:
                if not isinstance(item, dict):
                    continue
                text = str(item.get("text") or "").strip()
                if not text:
                    continue
                etype = str(item.get("type") or "OTHER").strip().upper().replace(" ", "_")
                if etype not in ENTITY_TYPES:
                    etype = "OTHER"
                entities.append(
                    {
                        "text": text,
                        "type": etype,
                        "confidence": _clamp_confidence(item.get("confidence"), default=70.0),
                    }
                )

        return {
            "cleaned_text": cleaned,
            "script_type": script_raw,
            "script_confidence": _clamp_confidence(
                parsed.get("script_confidence"),
                default=60.0,
            ),
            "entities": entities,
        }


def compute_overall_confidence(
    *,
    ocr_confidence: float,
    classification_confidence: float,
    extraction_confidence: float,
) -> float:
    """Weighted blend of OCR, classification, and extraction confidence."""
    overall = (
        0.25 * float(ocr_confidence)
        + 0.25 * float(classification_confidence)
        + 0.50 * float(extraction_confidence)
    )
    return max(0.0, min(100.0, round(overall, 2)))
