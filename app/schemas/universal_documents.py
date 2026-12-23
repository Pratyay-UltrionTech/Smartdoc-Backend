"""Response models for the Universal Document Intelligence API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.models.document_types import DocumentType, ExtractionStatus

ScriptType = Literal["HANDWRITTEN", "PRINTED", "MIXED"]


class TableData(BaseModel):
    """Frontend-ready table representation of dynamic structured data."""

    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)


class DocumentQuality(BaseModel):
    """Image / scan quality metrics shown before/with extraction results."""

    quality_score: float = Field(default=0.0, ge=0.0, le=100.0)
    readability_score: float = Field(default=0.0, ge=0.0, le=100.0)
    blur_score: float = Field(default=0.0, ge=0.0, le=100.0)
    brightness: float = Field(default=0.0, ge=0.0, le=100.0)
    contrast: float = Field(default=0.0, ge=0.0, le=100.0)
    rotation_degrees: float = 0.0
    rotation_detected: bool = False
    handwriting_detected: bool = False


class ScriptDetection(BaseModel):
    """Printed vs handwritten vs mixed classification."""

    script_type: ScriptType = "PRINTED"
    confidence: float = Field(default=0.0, ge=0.0, le=100.0)


class DetectedEntity(BaseModel):
    """A named entity extracted from OCR / cleaned text."""

    text: str
    type: str
    confidence: float = Field(default=0.0, ge=0.0, le=100.0)


class KeyHighlight(BaseModel):
    """Dynamic key-information card for the results dashboard."""

    label: str
    value: str


class DocumentUploadResponse(BaseModel):
    """Result of the full universal upload + AI extraction pipeline."""

    id: str = Field(description="Unique extraction / document identifier")
    document_name: str = Field(description="Original uploaded file name")
    document_type: DocumentType | None = Field(
        default=None,
        description="Detected or supplied document type",
    )
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Overall confidence (OCR + classification + extraction)",
    )
    reasoning: str | None = Field(
        default=None,
        description="AI classification reasoning for the detected document type",
    )
    structured_data: dict[str, Any] = Field(
        default_factory=dict,
        description="Dynamic AI-generated fields; schema varies by document",
    )
    table_data: TableData = Field(
        default_factory=TableData,
        description="Tabular view derived from structured_data for the UI",
    )
    page_count: int = Field(default=0, description="Number of pages / sheets processed")
    word_count: int = Field(default=0, description="Approximate word count of raw text")
    blob_url: str | None = Field(
        default=None,
        description="Blob storage SAS URL when upload succeeded",
    )
    status: ExtractionStatus = Field(
        default=ExtractionStatus.COMPLETED,
        description="Current processing status",
    )
    message: str = Field(
        default="Extraction completed.",
        description="Human-readable status message",
    )
    content_type: str | None = None
    file_extension: str | None = None
    size_bytes: int = 0
    raw_text: str | None = Field(
        default=None,
        description="Extracted text (may be truncated in list views)",
    )
    cleaned_text: str | None = Field(
        default=None,
        description="AI-corrected readable version of OCR text",
    )
    quality: DocumentQuality | None = None
    script: ScriptDetection | None = None
    entities: list[DetectedEntity] = Field(default_factory=list)
    key_highlights: list[KeyHighlight] = Field(default_factory=list)


class DocumentTypeResponse(BaseModel):
    """Result of Azure OpenAI document-type classification."""

    document_type: DocumentType = Field(description="Detected document category")
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
        description="Classification confidence score (0–100)",
    )
    reasoning: str | None = Field(
        default=None,
        description="Short model explanation for the classification",
    )
    document_name: str | None = Field(
        default=None,
        description="Source file name when provided",
    )
    message: str = Field(
        default="Document type detected.",
        description="Human-readable status message",
    )


class UniversalExtractionResponse(BaseModel):
    """A single universal extraction record."""

    id: str = Field(description="MongoDB document id")
    document_name: str
    document_type: DocumentType | None = None
    blob_url: str | None = None
    status: ExtractionStatus = ExtractionStatus.PENDING
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Overall extraction confidence (0–100)",
    )
    reasoning: str | None = Field(
        default=None,
        description="AI classification reasoning for the detected document type",
    )
    structured_data: dict[str, Any] = Field(
        default_factory=dict,
        description="Dynamic AI-generated fields; schema varies by document type",
    )
    table_data: TableData = Field(default_factory=TableData)
    raw_text: str | None = Field(
        default=None,
        description="Full OCR / extracted text when available",
    )
    cleaned_text: str | None = None
    quality: DocumentQuality | None = None
    script: ScriptDetection | None = None
    entities: list[DetectedEntity] = Field(default_factory=list)
    key_highlights: list[KeyHighlight] = Field(default_factory=list)
    page_count: int = 0
    word_count: int = 0
    created_at: datetime | None = None
    updated_at: datetime | None = None


class UniversalExtractionListResponse(BaseModel):
    """List wrapper for universal extractions."""

    items: list[UniversalExtractionResponse] = Field(default_factory=list)
    total: int = Field(default=0, description="Total number of matching records")
