from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.config import get_settings
from app.fields import EXTRACTABLE_FIELDS, FIELD_KEYS
from app.services.audit_service import MODULE_DOCUMENT_INTELLIGENCE, log_audit_event
from app.services.auth import CurrentUser, get_current_user
from app.services.extracted_store import (
    build_ai_data,
    diff_updated_fields,
    save_extraction_record,
)
from app.services.pipeline import DocumentIntelligencePipeline

router = APIRouter(prefix="/api/document-intelligence", tags=["document-intelligence"])


class SaveExtractionRequest(BaseModel):
    pdf_id: str = Field(min_length=1)
    pdfName: str = Field(min_length=1)
    blob_name: str = ""
    pageCount: int = 0
    wordCount: int = 0
    chunk_count: int = 0
    ai_fields: dict[str, str]
    reviewed_fields: dict[str, str]
    field_confidences: dict[str, float] = Field(default_factory=dict)


@router.get("/fields")
def list_fields() -> dict:
    return {"fields": EXTRACTABLE_FIELDS}


@router.post("/analyze")
async def analyze_document(
    file: UploadFile = File(...),
    user: CurrentUser = Depends(get_current_user),
) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="A file name is required.")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    log_audit_event(
        user_id=user.id,
        user_email=user.email,
        module=MODULE_DOCUMENT_INTELLIGENCE,
        action="UPLOAD",
        document_name=file.filename,
        status="SUCCESS",
        details={"bytes": len(data)},
    )

    settings = get_settings()
    pipeline = DocumentIntelligencePipeline(settings)

    try:
        result = pipeline.process(
            filename=file.filename,
            content_type=file.content_type or "application/octet-stream",
            data=data,
        )
    except ValueError as exc:
        log_audit_event(
            user_id=user.id,
            user_email=user.email,
            module=MODULE_DOCUMENT_INTELLIGENCE,
            action="ANALYZE",
            document_name=file.filename,
            status="FAILURE",
            details={"error": str(exc)},
        )
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        log_audit_event(
            user_id=user.id,
            user_email=user.email,
            module=MODULE_DOCUMENT_INTELLIGENCE,
            action="ANALYZE",
            document_name=file.filename,
            status="FAILURE",
            details={"error": str(exc)},
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    log_audit_event(
        user_id=user.id,
        user_email=user.email,
        module=MODULE_DOCUMENT_INTELLIGENCE,
        action="ANALYZE",
        document_name=file.filename,
        status="SUCCESS",
        details={"pdf_id": result.get("pdf_id") if isinstance(result, dict) else None},
    )
    return result


@router.post("/save")
def save_document(
    payload: SaveExtractionRequest,
    user: CurrentUser = Depends(get_current_user),
) -> dict:
    ai_fields = {key: str(payload.ai_fields.get(key, "")).strip() for key in FIELD_KEYS}
    reviewed = {
        key: str(payload.reviewed_fields.get(key, "")).strip() for key in FIELD_KEYS
    }
    confidences = {
        key: float(payload.field_confidences.get(key, 0.0)) for key in FIELD_KEYS
    }
    ai_data = build_ai_data(ai_fields, confidences)
    user_updated = diff_updated_fields(ai_fields, reviewed)

    try:
        saved = save_extraction_record(
            {
                "pdf_id": payload.pdf_id.strip(),
                "pdfName": payload.pdfName.strip(),
                "blob_name": payload.blob_name,
                "pageCount": payload.pageCount,
                "wordCount": payload.wordCount,
                "chunk_count": payload.chunk_count,
                "ai_data": ai_data,
                "user_updated_data": user_updated,
                "reviewed_fields": reviewed,
            },
            owner_id=user.id,
        )
    except Exception as exc:  # noqa: BLE001
        log_audit_event(
            user_id=user.id,
            user_email=user.email,
            module=MODULE_DOCUMENT_INTELLIGENCE,
            action="SAVE",
            document_name=payload.pdfName,
            status="FAILURE",
            details={"pdf_id": payload.pdf_id, "error": str(exc)},
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    log_audit_event(
        user_id=user.id,
        user_email=user.email,
        module=MODULE_DOCUMENT_INTELLIGENCE,
        action="SAVE",
        document_name=payload.pdfName,
        status="SUCCESS",
        details={"pdf_id": payload.pdf_id},
    )
    return saved
