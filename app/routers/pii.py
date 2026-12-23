"""FastAPI routes for the isolated PII & PHI Detector module."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.services.audit_service import MODULE_PII, log_audit_event
from app.services.auth import CurrentUser, get_current_user
from app.services.pii_detector import PiiDetectorError, analyze_document

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/pii",
    tags=["pii-detector"],
)


class PiiEntity(BaseModel):
    entity_type: str
    text: str
    start: int
    end: int
    confidence: float = Field(ge=0.0, le=1.0)


class PiiAnalyzeResponse(BaseModel):
    success: bool
    original_text: str
    masked_text: str
    entities: list[PiiEntity]
    file_extension: str
    masked_filename: str
    masked_content_type: str
    masked_file_base64: str


@router.post("/analyze", response_model=PiiAnalyzeResponse)
async def analyze_pii(
    file: UploadFile = File(...),
    user: CurrentUser = Depends(get_current_user),
) -> PiiAnalyzeResponse:
    """Upload a PDF, DOCX, or TXT file and detect/mask PII and PHI entities."""
    filename = file.filename or "document"
    try:
        data = await file.read()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to read upload for PII analyze")
        log_audit_event(
            user_id=user.id,
            user_email=user.email,
            module=MODULE_PII,
            action="PII_SCAN",
            document_name=filename,
            status="FAILURE",
            details={"error": f"read_failed: {exc}"},
        )
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded file: {exc}") from exc

    try:
        result = analyze_document(filename=filename, data=data)
    except HTTPException:
        raise
    except PiiDetectorError as exc:
        log_audit_event(
            user_id=user.id,
            user_email=user.email,
            module=MODULE_PII,
            action="PII_SCAN",
            document_name=filename,
            status="FAILURE",
            details={"error": str(exc)},
        )
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected PII analyze failure for %s", filename)
        log_audit_event(
            user_id=user.id,
            user_email=user.email,
            module=MODULE_PII,
            action="PII_SCAN",
            document_name=filename,
            status="FAILURE",
            details={"error": str(exc)},
        )
        raise HTTPException(
            status_code=500,
            detail=f"PII/PHI analysis failed: {exc}",
        ) from exc

    entities = [PiiEntity(**entity) for entity in result.get("entities") or []]
    log_audit_event(
        user_id=user.id,
        user_email=user.email,
        module=MODULE_PII,
        action="PII_SCAN",
        document_name=filename,
        status="SUCCESS",
        details={"entity_count": len(entities)},
    )
    return PiiAnalyzeResponse(
        success=bool(result.get("success")),
        original_text=str(result.get("original_text") or ""),
        masked_text=str(result.get("masked_text") or ""),
        entities=entities,
        file_extension=str(result.get("file_extension") or ""),
        masked_filename=str(result.get("masked_filename") or "document.masked"),
        masked_content_type=str(result.get("masked_content_type") or "application/octet-stream"),
        masked_file_base64=str(result.get("masked_file_base64") or ""),
    )
