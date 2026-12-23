from datetime import datetime, timezone
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.config import get_settings
from app.services.audit_service import MODULE_MULTI_DOC, log_audit_event
from app.services.auth import CurrentUser, assert_owner_or_admin, get_current_user
from app.services.blob_storage import BlobStorageService
from app.services.mongo import multi_doc_files_collection
from app.services.multi_doc_chat import MultiDocChatService
from app.services.multi_doc_ingest import MultiDocIngestService

router = APIRouter(tags=["multi-doc-qna"])


class ChatMultiDocRequest(BaseModel):
    question: str = Field(min_length=1)
    blob_names: list[str] = Field(default_factory=list)


class DeleteBlobRequest(BaseModel):
    blob_name: str = Field(min_length=1)


class DeleteMultipleBlobsRequest(BaseModel):
    blob_names: list[str] = Field(default_factory=list)


def _sanitize_filename(filename: str) -> str:
    safe = filename.replace("\\", "/").split("/")[-1]
    return "".join(ch if ch.isalnum() or ch in "._- " else "_" for ch in safe).strip() or "document"


def _assert_blob_access(blob_name: str, user: CurrentUser) -> None:
    """Ensure the blob is owned by the user (admins may access any)."""
    if user.is_admin:
        return
    record = multi_doc_files_collection().find_one({"blob_name": blob_name})
    assert_owner_or_admin(record, user)


@router.post("/api/upload-multi-doc")
async def upload_multi_doc(
    files: list[UploadFile] = File(...),
    user: CurrentUser = Depends(get_current_user),
) -> list[dict]:
    if not files:
        raise HTTPException(status_code=400, detail="At least one file is required.")

    settings = get_settings()
    blob_service = BlobStorageService(settings)
    ingest = MultiDocIngestService(settings)
    results: list[dict] = []
    files_coll = multi_doc_files_collection()

    for file in files:
        original_name = file.filename or "document"
        safe_name = _sanitize_filename(original_name)
        data = await file.read()
        size = len(data)
        blob_name = f"{uuid4().hex}_{safe_name}"
        uploaded_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")

        try:
            if not data:
                raise ValueError("Uploaded file is empty.")

            blob_service.upload_as(
                blob_name,
                data,
                file.content_type or "application/octet-stream",
            )
            chunk_count = ingest.process_blob(
                blob_name=blob_name,
                filename=original_name,
                data=data,
            )
            files_coll.insert_one(
                {
                    "blob_name": blob_name,
                    "filename": original_name,
                    "owner_id": user.id,
                    "created_at": datetime.now(timezone.utc),
                }
            )
            results.append(
                {
                    "name": original_name,
                    "date": uploaded_at,
                    "status": "Uploaded",
                    "size": size,
                    "blob_name": blob_name,
                    "chunk_count": chunk_count,
                }
            )
            log_audit_event(
                user_id=user.id,
                user_email=user.email,
                module=MODULE_MULTI_DOC,
                action="MULTI_DOC_UPLOAD",
                document_name=original_name,
                status="SUCCESS",
                details={"blob_name": blob_name, "chunk_count": chunk_count},
            )
        except Exception as exc:  # noqa: BLE001
            results.append(
                {
                    "name": original_name,
                    "date": uploaded_at,
                    "status": "Failed",
                    "size": size,
                    "blob_name": blob_name,
                    "error": str(exc),
                }
            )
            log_audit_event(
                user_id=user.id,
                user_email=user.email,
                module=MODULE_MULTI_DOC,
                action="MULTI_DOC_UPLOAD",
                document_name=original_name,
                status="FAILURE",
                details={"error": str(exc)},
            )

    return results


@router.post("/api/chat-multidoc")
def chat_multidoc(
    payload: ChatMultiDocRequest,
    user: CurrentUser = Depends(get_current_user),
) -> dict:
    question = payload.question.strip()
    blob_names = [name.strip() for name in payload.blob_names if name.strip()]
    if not question:
        raise HTTPException(status_code=400, detail="Question is required.")
    if not blob_names:
        raise HTTPException(
            status_code=400,
            detail="Upload at least one document before asking a question.",
        )

    for blob_name in blob_names:
        _assert_blob_access(blob_name, user)

    try:
        answer = MultiDocChatService(get_settings()).answer(
            question=question,
            blob_names=blob_names,
        )
    except Exception as exc:  # noqa: BLE001
        log_audit_event(
            user_id=user.id,
            user_email=user.email,
            module=MODULE_MULTI_DOC,
            action="CHAT",
            status="FAILURE",
            details={"blob_count": len(blob_names), "error": str(exc)},
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    log_audit_event(
        user_id=user.id,
        user_email=user.email,
        module=MODULE_MULTI_DOC,
        action="CHAT",
        status="SUCCESS",
        details={"blob_count": len(blob_names), "question_len": len(question)},
    )
    return answer


@router.post("/api/delete-blob")
def delete_blob(
    payload: DeleteBlobRequest,
    user: CurrentUser = Depends(get_current_user),
) -> dict:
    blob_name = payload.blob_name.strip()
    if not blob_name:
        raise HTTPException(status_code=400, detail="blob_name is required.")

    _assert_blob_access(blob_name, user)

    settings = get_settings()
    blob_service = BlobStorageService(settings)
    ingest = MultiDocIngestService(settings)

    removed = ingest.delete_by_blob(blob_name)
    try:
        blob_service.delete(blob_name)
    except Exception:  # noqa: BLE001
        # Index cleanup still counts as success if blob already gone
        pass
    multi_doc_files_collection().delete_one({"blob_name": blob_name})

    return {"ok": True, "blob_name": blob_name, "removed_chunks": removed}


@router.post("/api/delete-multiple-blobs")
def delete_multiple_blobs(
    payload: DeleteMultipleBlobsRequest,
    user: CurrentUser = Depends(get_current_user),
) -> dict:
    settings = get_settings()
    blob_service = BlobStorageService(settings)
    ingest = MultiDocIngestService(settings)
    files_coll = multi_doc_files_collection()

    names = [name.strip() for name in payload.blob_names if name.strip()]
    for name in names:
        _assert_blob_access(name, user)

    deleted: list[str] = []
    for name in names:
        ingest.delete_by_blob(name)
        try:
            blob_service.delete(name)
        except Exception:  # noqa: BLE001
            pass
        files_coll.delete_one({"blob_name": name})
        deleted.append(name)

    return {"ok": True, "deleted": deleted}
