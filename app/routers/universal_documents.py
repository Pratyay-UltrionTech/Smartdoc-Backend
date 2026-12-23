"""FastAPI routes for Universal Document Intelligence.

Provides upload (full AI pipeline), list, get, delete, detect-type, and analytics.
Existing Document Intelligence / Q&A / compare APIs are unaffected.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from app.models.document_types import DocumentType
from app.schemas.universal_documents import (
    DocumentTypeResponse,
    DocumentUploadResponse,
    UniversalExtractionListResponse,
    UniversalExtractionResponse,
)
from app.services import universal_analytics as udi_analytics
from app.services.audit_service import MODULE_UNIVERSAL, log_audit_event
from app.services.auth import CurrentUser, get_current_user
from app.services.universal_document_service import (
    UniversalDocumentService,
    validate_supported_file,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/universal-documents",
    tags=["universal-documents"],
)


class ActivityLogRequest(BaseModel):
    event: str = Field(min_length=1)
    label: str = Field(min_length=1)
    detail: str = ""


def _analytics_params(
    period: str,
    date_from: str | None,
    date_to: str | None,
    document_type: str | None,
    user: CurrentUser,
) -> dict[str, Any]:
    return {
        "period": period,
        "date_from": date_from,
        "date_to": date_to,
        "document_type": document_type,
        "owner_id": user.id,
        "is_admin": user.is_admin,
    }


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_universal_document(
    file: UploadFile = File(...),
    document_type: DocumentType | None = Form(default=None),
    user: CurrentUser = Depends(get_current_user),
) -> DocumentUploadResponse:
    """Upload a document and run the full dynamic extraction pipeline."""
    filename = file.filename or "document"
    service = UniversalDocumentService()
    try:
        result = await service.upload_document(
            file=file,
            document_type=document_type,
            user=user,
        )
    except HTTPException as exc:
        log_audit_event(
            user_id=user.id,
            user_email=user.email,
            module=MODULE_UNIVERSAL,
            action="UPLOAD",
            document_name=filename,
            status="FAILURE",
            details={"detail": str(exc.detail)},
        )
        raise
    except Exception as exc:  # noqa: BLE001
        log_audit_event(
            user_id=user.id,
            user_email=user.email,
            module=MODULE_UNIVERSAL,
            action="UPLOAD",
            document_name=filename,
            status="FAILURE",
            details={"error": str(exc)},
        )
        raise

    log_audit_event(
        user_id=user.id,
        user_email=user.email,
        module=MODULE_UNIVERSAL,
        action="UPLOAD",
        document_name=filename,
        status="SUCCESS",
        details={"extraction_id": getattr(result, "id", None)},
    )
    log_audit_event(
        user_id=user.id,
        user_email=user.email,
        module=MODULE_UNIVERSAL,
        action="EXTRACTION",
        document_name=filename,
        status="SUCCESS",
        details={
            "extraction_id": getattr(result, "id", None),
            "document_type": str(getattr(result, "document_type", "") or ""),
        },
    )
    return result


@router.get("/list", response_model=UniversalExtractionListResponse)
def list_universal_documents(
    user: CurrentUser = Depends(get_current_user),
) -> UniversalExtractionListResponse:
    """List all universal extraction records."""
    return UniversalDocumentService().list_extractions(user)


@router.post("/detect-type", response_model=DocumentTypeResponse)
async def detect_document_type(
    file: UploadFile = File(...),
    user: CurrentUser = Depends(get_current_user),
) -> DocumentTypeResponse:
    """Extract text and classify document type via Azure OpenAI."""
    filename = file.filename or "document"
    validate_supported_file(file.filename)
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        result = UniversalDocumentService().detect_document_type(
            filename=file.filename,
            data=data,
        )
    except HTTPException as exc:
        log_audit_event(
            user_id=user.id,
            user_email=user.email,
            module=MODULE_UNIVERSAL,
            action="TYPE_DETECTION",
            document_name=filename,
            status="FAILURE",
            details={"detail": str(exc.detail)},
        )
        raise
    except Exception as exc:  # noqa: BLE001
        log_audit_event(
            user_id=user.id,
            user_email=user.email,
            module=MODULE_UNIVERSAL,
            action="TYPE_DETECTION",
            document_name=filename,
            status="FAILURE",
            details={"error": str(exc)},
        )
        raise

    log_audit_event(
        user_id=user.id,
        user_email=user.email,
        module=MODULE_UNIVERSAL,
        action="TYPE_DETECTION",
        document_name=filename,
        status="SUCCESS",
        details={"document_type": str(getattr(result, "document_type", "") or "")},
    )
    return result


# ---- Analytics (must be registered before /{extraction_id}) ----


@router.get("/analytics/overview")
def analytics_overview(
    period: str = Query(default="30d"),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    document_type: str | None = Query(default=None),
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    try:
        return udi_analytics.overview_analytics(
            **_analytics_params(period, date_from, date_to, document_type, user)
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/analytics/document-types")
def analytics_document_types(
    period: str = Query(default="30d"),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    document_type: str | None = Query(default=None),
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    try:
        return udi_analytics.document_type_analytics(
            **_analytics_params(period, date_from, date_to, document_type, user)
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/analytics/confidence")
def analytics_confidence(
    period: str = Query(default="30d"),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    document_type: str | None = Query(default=None),
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    try:
        return udi_analytics.confidence_analytics(
            **_analytics_params(period, date_from, date_to, document_type, user)
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/analytics/processing")
def analytics_processing(
    period: str = Query(default="30d"),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    document_type: str | None = Query(default=None),
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    try:
        return udi_analytics.processing_analytics(
            **_analytics_params(period, date_from, date_to, document_type, user)
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/analytics/banking")
def analytics_banking(
    period: str = Query(default="30d"),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    document_type: str | None = Query(default=None),
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    try:
        return udi_analytics.banking_analytics(
            **_analytics_params(period, date_from, date_to, document_type, user)
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/analytics/handwritten")
def analytics_handwritten(
    period: str = Query(default="30d"),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    document_type: str | None = Query(default=None),
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    try:
        return udi_analytics.handwritten_analytics(
            **_analytics_params(period, date_from, date_to, document_type, user)
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/analytics/entities")
def analytics_entities(
    period: str = Query(default="30d"),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    document_type: str | None = Query(default=None),
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    try:
        return udi_analytics.entity_analytics(
            **_analytics_params(period, date_from, date_to, document_type, user)
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/analytics/quality")
def analytics_quality(
    period: str = Query(default="30d"),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    document_type: str | None = Query(default=None),
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    try:
        return udi_analytics.quality_analytics(
            **_analytics_params(period, date_from, date_to, document_type, user)
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/analytics/activity")
def analytics_activity(
    period: str = Query(default="30d"),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    document_type: str | None = Query(default=None),
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    try:
        return udi_analytics.activity_feed(
            **_analytics_params(period, date_from, date_to, document_type, user)
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/analytics/export")
def analytics_export(
    period: str = Query(default="30d"),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    document_type: str | None = Query(default=None),
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    try:
        return udi_analytics.export_bundle(
            **_analytics_params(period, date_from, date_to, document_type, user)
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/analytics/activity")
def analytics_log_activity(
    payload: ActivityLogRequest,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    _ = user
    return udi_analytics.log_activity(
        event=payload.event.strip(),
        label=payload.label.strip(),
        detail=payload.detail.strip(),
    )


@router.get("/{extraction_id}", response_model=UniversalExtractionResponse)
def get_universal_document(
    extraction_id: str,
    user: CurrentUser = Depends(get_current_user),
) -> UniversalExtractionResponse:
    """Retrieve a single universal extraction by id."""
    return UniversalDocumentService().get_extraction(extraction_id, user)


@router.delete("/{extraction_id}")
def delete_universal_document(
    extraction_id: str,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    """Delete a universal extraction by id."""
    return UniversalDocumentService().delete_extraction(extraction_id, user)
