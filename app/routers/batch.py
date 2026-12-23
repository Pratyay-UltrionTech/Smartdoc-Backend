"""Batch Processing API — isolated demo job scheduling module."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.services import batch_service, batch_upload_service, scheduler_service
from app.services.audit_service import MODULE_BATCH, log_audit_event
from app.services.auth import CurrentUser, get_current_user

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/batch", tags=["batch-processing"])


class BatchJobCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    document_type: str = Field(min_length=1)
    frequency: str = Field(min_length=1)
    time: str = Field(min_length=4, max_length=5)
    enabled: bool = True


class BatchJobUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    document_type: str | None = None
    frequency: str | None = None
    time: str | None = Field(default=None, min_length=4, max_length=5)
    enabled: bool | None = None


@router.get("/summary")
def get_batch_summary(user: CurrentUser = Depends(get_current_user)) -> dict[str, Any]:
    return batch_service.batch_dashboard(owner_id=user.id, is_admin=user.is_admin)


@router.get("/jobs")
def get_batch_jobs(user: CurrentUser = Depends(get_current_user)) -> dict[str, Any]:
    items = batch_service.list_jobs(owner_id=user.id, is_admin=user.is_admin)
    return {"items": items}


@router.get("/jobs/{job_id}")
def get_batch_job(
    job_id: str,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    job = batch_service.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Batch job not found.")
    if not user.is_admin and job.get("owner_id") != user.id:
        raise HTTPException(status_code=404, detail="Batch job not found.")
    return {"job": job}


@router.post("/jobs")
def create_batch_job(
    payload: BatchJobCreateRequest,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    job = batch_service.create_job(
        name=payload.name,
        document_type=payload.document_type,
        frequency=payload.frequency,
        time=payload.time,
        enabled=payload.enabled,
        created_by=user.email,
        owner_id=user.id,
    )
    scheduler_service.schedule_job(job)
    logger.info("Batch job created id=%s owner_id=%s", job.get("id"), user.id)
    log_audit_event(
        user_id=user.id,
        user_email=user.email,
        module=MODULE_BATCH,
        action="BATCH_JOB_CREATED",
        document_name=job["name"],
        status="SUCCESS",
        details={"job_id": job["id"], "frequency": job["frequency"], "time": job["time"]},
    )
    return {"ok": True, "job": job}


@router.put("/jobs/{job_id}")
def update_batch_job(
    job_id: str,
    payload: BatchJobUpdateRequest,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    job = batch_service.update_job(
        job_id=job_id,
        name=payload.name,
        document_type=payload.document_type,
        frequency=payload.frequency,
        time=payload.time,
        enabled=payload.enabled,
        actor_id=user.id,
        is_admin=user.is_admin,
    )
    scheduler_service.schedule_job(job)
    log_audit_event(
        user_id=user.id,
        user_email=user.email,
        module=MODULE_BATCH,
        action="BATCH_JOB_UPDATED",
        document_name=job["name"],
        status="SUCCESS",
        details={"job_id": job["id"], "enabled": job["enabled"]},
    )
    return {"ok": True, "job": job}


@router.delete("/jobs/{job_id}")
def delete_batch_job(
    job_id: str,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    job = batch_service.delete_job(job_id=job_id, actor_id=user.id, is_admin=user.is_admin)
    scheduler_service.unschedule_job(job_id)
    logger.info("Batch job deleted id=%s actor=%s", job_id, user.id)
    log_audit_event(
        user_id=user.id,
        user_email=user.email,
        module=MODULE_BATCH,
        action="BATCH_JOB_DELETED",
        document_name=job["name"],
        status="SUCCESS",
        details={"job_id": job_id},
    )
    return {"ok": True, "id": job_id}


@router.get("/runs")
def get_batch_runs(
    limit: int = Query(default=100, ge=1, le=200),
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    items = batch_service.list_runs(limit=limit, owner_id=user.id, is_admin=user.is_admin)
    return {"items": items}


@router.post("/jobs/{job_id}/run-now")
def run_batch_job_now(
    job_id: str,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    job = batch_service.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Batch job not found.")
    if not user.is_admin and job.get("owner_id") != user.id:
        raise HTTPException(status_code=404, detail="Batch job not found.")

    run = batch_service.execute_job(
        job=job,
        triggered_by="manual",
        actor_email=user.email,
    )
    log_audit_event(
        user_id=user.id,
        user_email=user.email,
        module=MODULE_BATCH,
        action="BATCH_JOB_EXECUTED",
        document_name=job["name"],
        status=str(run.get("status") or "SUCCESS"),
        details={
            "job_id": job_id,
            "triggered_by": "manual",
            "documents_processed": run.get("documents_processed"),
            "duration_seconds": run.get("duration_seconds"),
            "run_id": run.get("id"),
        },
    )
    return {"ok": True, "run": run}


@router.get("/jobs/{job_id}/uploads")
def list_job_uploads(
    job_id: str,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    items = batch_upload_service.list_uploads_for_job(
        job_id=job_id,
        owner_id=user.id,
        is_admin=user.is_admin,
    )
    return {"items": items}


@router.post("/uploads")
async def upload_batch_files(
    files: list[UploadFile] = File(...),
    job_id: str = Form(...),
    document_type: str | None = Form(default=None),
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    if not job_id.strip():
        raise HTTPException(status_code=400, detail="job_id is required.")
    if len(files) > batch_upload_service.MAX_FILES_PER_BATCH:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum {batch_upload_service.MAX_FILES_PER_BATCH} files per upload batch.",
        )

    payload: list[dict[str, Any]] = []
    total_bytes = 0
    for upload in files:
        data = await upload.read()
        total_bytes += len(data)
        if total_bytes > batch_upload_service.MAX_TOTAL_UPLOAD_BYTES:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Total upload size exceeds the "
                    f"{batch_upload_service.MAX_TOTAL_UPLOAD_BYTES // (1024 * 1024)} MB batch limit."
                ),
            )
        payload.append(
            {
                "filename": upload.filename or "document",
                "content_type": upload.content_type or "application/octet-stream",
                "data": data,
            }
        )
    items = batch_upload_service.enqueue_uploads(
        job_id=job_id.strip(),
        files=payload,
        owner_id=user.id,
        created_by=user.email,
        is_admin=user.is_admin,
        document_type=document_type,
    )
    logger.info(
        "Batch files uploaded job_id=%s count=%s user=%s",
        job_id,
        len(items),
        user.id,
    )
    for item in items:
        log_audit_event(
            user_id=user.id,
            user_email=user.email,
            module=MODULE_BATCH,
            action="BATCH_FILE_UPLOADED",
            document_name=item.get("filename"),
            status="SUCCESS",
            details={
                "upload_id": item.get("id"),
                "job_id": item.get("job_id"),
                "status": item.get("status"),
            },
        )
    return {"ok": True, "items": items}


@router.get("/uploads")
def list_batch_uploads(user: CurrentUser = Depends(get_current_user)) -> dict[str, Any]:
    items = batch_upload_service.list_uploads(owner_id=user.id, is_admin=user.is_admin)
    return {"items": items}


@router.get("/uploads/{upload_id}")
def get_batch_upload(
    upload_id: str,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    item = batch_upload_service.get_upload(
        upload_id=upload_id,
        owner_id=user.id,
        is_admin=user.is_admin,
    )
    return {"item": item}


@router.get("/uploads/{upload_id}/file")
def download_batch_upload_file(
    upload_id: str,
    user: CurrentUser = Depends(get_current_user),
) -> FileResponse:
    path, content_type, filename = batch_upload_service.get_upload_file(
        upload_id=upload_id,
        owner_id=user.id,
        is_admin=user.is_admin,
    )
    return FileResponse(
        path=path,
        media_type=content_type,
        filename=filename,
        content_disposition_type="inline",
    )


@router.post("/uploads/{upload_id}/retry")
def retry_batch_upload(
    upload_id: str,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    logger.info("Batch upload retry upload_id=%s user=%s", upload_id, user.id)
    item = batch_upload_service.retry_upload(
        upload_id=upload_id,
        owner_id=user.id,
        is_admin=user.is_admin,
    )
    log_audit_event(
        user_id=user.id,
        user_email=user.email,
        module=MODULE_BATCH,
        action="BATCH_FILE_UPLOADED",
        document_name=item.get("filename"),
        status="SUCCESS",
        details={"upload_id": upload_id, "retried": True, "status": item.get("status")},
    )
    return {"ok": True, "item": item}


@router.delete("/uploads/{upload_id}")
def delete_batch_upload(
    upload_id: str,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    item = batch_upload_service.delete_upload(
        upload_id=upload_id,
        owner_id=user.id,
        is_admin=user.is_admin,
    )
    log_audit_event(
        user_id=user.id,
        user_email=user.email,
        module=MODULE_BATCH,
        action="BATCH_FILE_DELETED",
        document_name=item.get("filename"),
        status="SUCCESS",
        details={"upload_id": upload_id},
    )
    return {"ok": True, "id": upload_id}
