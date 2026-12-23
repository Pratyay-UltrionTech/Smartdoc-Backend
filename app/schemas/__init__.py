"""Pydantic request/response schemas for SmartDoc APIs."""

from app.schemas.universal_documents import (
    DocumentTypeResponse,
    DocumentUploadResponse,
    TableData,
    UniversalExtractionListResponse,
    UniversalExtractionResponse,
)

__all__ = [
    "DocumentUploadResponse",
    "DocumentTypeResponse",
    "TableData",
    "UniversalExtractionResponse",
    "UniversalExtractionListResponse",
]
