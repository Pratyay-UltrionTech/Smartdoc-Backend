"""Batch multi-file upload + simulated extraction (demo only).

Does not call Document Intelligence or Universal DI pipelines.
"""

from __future__ import annotations

import logging
import random
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bson import ObjectId
from fastapi import HTTPException

from app.services.mongo import batch_uploads_collection

logger = logging.getLogger(__name__)

STATUS_QUEUED = "queued"
STATUS_UPLOADED = "uploaded"
STATUS_EXTRACTED = "extracted"
STATUS_FAILED = "failed"

ALLOWED_EXTENSIONS = frozenset({".pdf", ".docx", ".txt", ".png", ".jpg", ".jpeg"})
MAX_FILES_PER_BATCH = 20
MAX_FILE_BYTES = 40 * 1024 * 1024
MAX_TOTAL_UPLOAD_BYTES = MAX_FILES_PER_BATCH * MAX_FILE_BYTES
DOCUMENT_TYPES = frozenset({"Insurance", "Bank Statement", "Audit Report", "Generic"})

# Local demo storage for preview/download (bytes were previously discarded).
_BATCH_FILES_ROOT = Path(__file__).resolve().parents[2] / "data" / "batch_uploads"
_PROCESS_LOCKS: dict[str, threading.Lock] = {}
_PROCESS_LOCKS_GUARD = threading.Lock()
_WORKER_SEMAPHORE = threading.Semaphore(4)


def _process_lock_for(upload_id: str) -> threading.Lock:
    with _PROCESS_LOCKS_GUARD:
        lock = _PROCESS_LOCKS.get(upload_id)
        if lock is None:
            lock = threading.Lock()
            _PROCESS_LOCKS[upload_id] = lock
        return lock


def _safe_content_type(filename: str, content_type: str | None) -> str:
    ext = Path(filename).suffix.lower()
    defaults = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".txt": "text/plain",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
    }
    provided = (content_type or "").strip().lower()
    if provided and provided != "application/octet-stream":
        return provided
    return defaults.get(ext, "application/octet-stream")


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _oid(upload_id: str) -> ObjectId:
    try:
        return ObjectId(upload_id)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="Invalid upload id.") from exc


def _storage_dir(upload_id: str) -> Path:
    return _BATCH_FILES_ROOT / str(upload_id)


def _safe_filename(filename: str) -> str:
    name = Path(str(filename or "document")).name.strip() or "document"
    return name.replace("\x00", "")


def _persist_file(upload_id: str, filename: str, data: bytes) -> str:
    directory = _storage_dir(upload_id)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / _safe_filename(filename)
    path.write_bytes(data)
    return str(path)


def _delete_persisted_file(doc: dict[str, Any]) -> None:
    upload_id = str(doc.get("_id") or "")
    storage_path = str(doc.get("storage_path") or "").strip()
    try:
        if storage_path:
            path = Path(storage_path)
            if path.is_file():
                path.unlink(missing_ok=True)
        directory = _storage_dir(upload_id)
        if directory.is_dir():
            shutil.rmtree(directory, ignore_errors=True)
    except Exception:  # noqa: BLE001
        logger.exception("Failed to remove stored batch file for %s", upload_id)


def ensure_upload_indexes() -> None:
    try:
        _BATCH_FILES_ROOT.mkdir(parents=True, exist_ok=True)
        coll = batch_uploads_collection()
        coll.create_index([("created_at", -1)])
        coll.create_index([("owner_id", 1), ("created_at", -1)])
        coll.create_index([("status", 1)])
        coll.create_index([("job_id", 1), ("created_at", -1)])
        coll.create_index([("owner_id", 1), ("job_id", 1)])
    except Exception:  # noqa: BLE001
        logger.exception("Failed to ensure batch_uploads indexes")


def _infer_document_type(filename: str) -> str:
    name = filename.lower()
    if any(token in name for token in ("insur", "policy", "claim")):
        return "Insurance"
    if any(token in name for token in ("bank", "statement", "account")):
        return "Bank Statement"
    if any(token in name for token in ("audit", "compliance")):
        return "Audit Report"
    return "Generic"


def _generate_extracted_data(*, filename: str, document_type: str) -> dict[str, Any]:
    """Runtime-generated demo extraction table values."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    suffix = random.randint(1000, 9999)
    base = {
        "document_name": filename,
        "document_type": document_type,
        "extraction_confidence": round(random.uniform(86.0, 98.5), 1),
        "page_count": random.randint(1, 18),
        "processed_at": _now_iso(),
    }
    if document_type == "Insurance":
        return {
            **base,
            "policy_number": f"PL-{stamp}-{suffix}",
            "insured_name": random.choice(["Aarav Mehta", "Priya Sharma", "Rohan Kapoor"]),
            "provider_name": random.choice(["HDFC Life", "ICICI Prudential", "SBI Life"]),
            "premium_amount": f"Rs. {random.randint(25, 120) * 1000:,}",
            "policy_status": "Active",
            "sum_assured": f"Rs. {random.randint(5, 50)}0,00,000",
        }
    if document_type == "Bank Statement":
        return {
            **base,
            "account_number": f"XXXX{random.randint(1000, 9999)}",
            "account_holder": random.choice(["Neha Verma", "Kabir Singh", "Ananya Iyer"]),
            "bank_name": random.choice(["HDFC Bank", "ICICI Bank", "Axis Bank"]),
            "opening_balance": f"Rs. {random.randint(10, 90) * 1000:,}.00",
            "closing_balance": f"Rs. {random.randint(20, 150) * 1000:,}.00",
            "statement_period": f"{stamp[:4]}-{stamp[4:6]}",
        }
    if document_type == "Audit Report":
        return {
            **base,
            "audit_id": f"AUD-{stamp}-{suffix}",
            "auditor": random.choice(["Deloitte", "EY", "KPMG", "PwC"]),
            "risk_rating": random.choice(["Low", "Medium", "High"]),
            "findings_count": random.randint(2, 12),
            "recommendation": "Remediate open control gaps within 30 days",
            "report_status": "Final",
        }
    return {
        **base,
        "reference_id": f"GEN-{stamp}-{suffix}",
        "category": "Unclassified",
        "language": "en",
        "summary": f"Simulated extraction for {filename}",
        "status": "Processed",
    }


def _default_page_count(*, content_type: str, filename: str) -> int:
    """Fallback page count for extracted docs that predate page_count in templates."""
    lower_name = filename.lower()
    if content_type.startswith("image/") or lower_name.endswith(
        (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp")
    ):
        return 1
    return random.randint(1, 18)


def _serialize_upload(doc: dict[str, Any], *, include_data: bool = False) -> dict[str, Any]:
    upload_id = str(doc.get("_id") or "")
    storage_path = str(doc.get("storage_path") or "").strip()
    has_file = bool(storage_path and Path(storage_path).is_file())
    extracted = dict(doc.get("extracted_data")) if isinstance(doc.get("extracted_data"), dict) else {}
    confidence = extracted.get("extraction_confidence")
    page_count = extracted.get("page_count")
    status = str(doc.get("status") or STATUS_QUEUED)
    content_type = str(doc.get("content_type") or "")
    filename = str(doc.get("filename") or "")
    # Backfill older extracted records that never received page_count.
    if page_count is None and status == STATUS_EXTRACTED and extracted:
        page_count = _default_page_count(content_type=content_type, filename=filename)
        extracted["page_count"] = page_count
        try:
            batch_uploads_collection().update_one(
                {"_id": doc["_id"]},
                {"$set": {"extracted_data.page_count": page_count, "updated_at": _now_iso()}},
            )
        except Exception:  # noqa: BLE001
            logger.exception("Failed to backfill page_count for upload_id=%s", upload_id)
    payload = {
        "id": upload_id,
        "job_id": str(doc.get("job_id") or ""),
        "filename": filename,
        "content_type": content_type,
        "size_bytes": int(doc.get("size_bytes") or 0),
        "document_type": str(doc.get("document_type") or "Generic"),
        "status": status,
        "owner_id": str(doc.get("owner_id") or ""),
        "created_by": str(doc.get("created_by") or ""),
        "created_at": str(doc.get("created_at") or ""),
        "updated_at": str(doc.get("updated_at") or ""),
        "error": doc.get("error"),
        "has_file": has_file,
        "file_url": f"/api/batch/uploads/{upload_id}/file" if has_file else None,
        "extraction_confidence": confidence,
        "page_count": page_count,
        # Always include extracted_data so Results search/export work without N+1 detail calls.
        "extracted_data": extracted,
    }
    if include_data:
        payload["extracted_table"] = [
            {"field": str(key), "value": "" if value is None else str(value)}
            for key, value in extracted.items()
        ]
    return payload


def _set_status(upload_id: ObjectId, status: str, **extra: Any) -> None:
    updates = {"status": status, "updated_at": _now_iso(), **extra}
    batch_uploads_collection().update_one({"_id": upload_id}, {"$set": updates})


def _process_upload(upload_id: str) -> None:
    """Simulate queued → uploaded → extracted progression."""
    lock = _process_lock_for(upload_id)
    if not lock.acquire(blocking=False):
        logger.info("Skipping duplicate processing for upload_id=%s", upload_id)
        return
    acquired_slot = _WORKER_SEMAPHORE.acquire(blocking=True, timeout=120)
    if not acquired_slot:
        lock.release()
        logger.warning("Worker slot timeout for upload_id=%s", upload_id)
        try:
            _set_status(ObjectId(upload_id), STATUS_FAILED, error="Processing queue busy. Please retry.")
        except Exception:  # noqa: BLE001
            pass
        return
    try:
        oid = ObjectId(upload_id)
        time.sleep(random.uniform(0.8, 1.6))
        doc = batch_uploads_collection().find_one({"_id": oid})
        if not doc:
            return
        # Skip if another retry already moved this document forward unexpectedly.
        current = str(doc.get("status") or "")
        if current not in {STATUS_QUEUED, STATUS_UPLOADED, STATUS_FAILED}:
            if current == STATUS_EXTRACTED:
                return
        _set_status(oid, STATUS_UPLOADED)
        logger.info("Batch upload processing started upload_id=%s filename=%s", upload_id, doc.get("filename"))

        time.sleep(random.uniform(1.0, 2.2))
        doc = batch_uploads_collection().find_one({"_id": oid})
        if not doc:
            return
        document_type = str(doc.get("document_type") or "Generic")
        filename = str(doc.get("filename") or "document")
        extracted = _generate_extracted_data(filename=filename, document_type=document_type)
        _set_status(oid, STATUS_EXTRACTED, extracted_data=extracted)
        logger.info("Batch upload extraction completed upload_id=%s", upload_id)
        try:
            from app.services.audit_service import MODULE_BATCH, log_audit_event

            log_audit_event(
                user_id=str(doc.get("owner_id") or ""),
                user_email=str(doc.get("created_by") or ""),
                module=MODULE_BATCH,
                action="BATCH_FILE_EXTRACTED",
                document_name=filename,
                status="SUCCESS",
                details={"upload_id": upload_id, "document_type": document_type, "job_id": str(doc.get("job_id") or "")},
            )
        except Exception:  # noqa: BLE001
            logger.exception("Failed to write BATCH_FILE_EXTRACTED audit for %s", upload_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Batch upload simulation failed for %s", upload_id)
        try:
            _set_status(ObjectId(upload_id), STATUS_FAILED, error=str(exc)[:500])
        except Exception:  # noqa: BLE001
            pass
    finally:
        _WORKER_SEMAPHORE.release()
        lock.release()
        with _PROCESS_LOCKS_GUARD:
            # Drop idle locks to avoid unbounded growth.
            existing = _PROCESS_LOCKS.get(upload_id)
            if existing is lock and not lock.locked():
                _PROCESS_LOCKS.pop(upload_id, None)


def _validate_upload_item(item: dict[str, Any], document_type: str | None, job_document_type: str) -> dict[str, Any]:
    filename = str(item.get("filename") or "document")
    extension = Path(filename).suffix.lower()
    if not extension or extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type for {filename}. Allowed: PDF, DOCX, TXT, PNG, JPG, JPEG.",
        )
    data = item.get("data") or b""
    size = len(data)
    if size <= 0:
        raise HTTPException(status_code=400, detail=f"{filename} is empty.")
    if size > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"{filename} exceeds the 40 MB limit.",
        )
    override = (document_type or "").strip()
    if override and override not in DOCUMENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid document_type. Allowed: {', '.join(sorted(DOCUMENT_TYPES))}",
        )
    inferred = override or job_document_type or _infer_document_type(filename)
    return {
        "filename": filename,
        "content_type": _safe_content_type(filename, str(item.get("content_type") or "")),
        "data": data,
        "size_bytes": size,
        "document_type": inferred,
    }


def enqueue_uploads(
    *,
    job_id: str,
    files: list[dict[str, Any]],
    owner_id: str,
    created_by: str,
    is_admin: bool = False,
    document_type: str | None = None,
) -> list[dict[str, Any]]:
    """Create queued upload records owned by a batch job and start simulated processing.

    ``files`` items: ``{filename, content_type, data: bytes}``
    Validates the entire batch before inserting any records.
    """
    from app.services import batch_service

    job = batch_service.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Batch job not found.")
    if not is_admin and str(job.get("owner_id") or "") != owner_id:
        raise HTTPException(status_code=404, detail="Batch job not found.")

    if not files:
        raise HTTPException(status_code=400, detail="At least one file is required.")
    if len(files) > MAX_FILES_PER_BATCH:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum {MAX_FILES_PER_BATCH} files per upload batch.",
        )

    job_document_type = str(job.get("document_type") or "").strip()
    clean_job_id = str(job.get("id") or job_id)

    # Validate all files first so a late failure never leaves partial inserts.
    validated = [_validate_upload_item(item, document_type, job_document_type) for item in files]
    total_bytes = sum(int(item["size_bytes"]) for item in validated)
    if total_bytes > MAX_TOTAL_UPLOAD_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Total upload size exceeds the {MAX_TOTAL_UPLOAD_BYTES // (1024 * 1024)} MB batch limit.",
        )

    created: list[dict[str, Any]] = []
    inserted_ids: list[ObjectId] = []
    try:
        for item in validated:
            now = _now_iso()
            doc = {
                "job_id": clean_job_id,
                "filename": item["filename"],
                "content_type": item["content_type"],
                "size_bytes": item["size_bytes"],
                "document_type": item["document_type"],
                "status": STATUS_QUEUED,
                "extracted_data": {},
                "error": None,
                "storage_path": None,
                "owner_id": owner_id,
                "created_by": created_by,
                "created_at": now,
                "updated_at": now,
            }
            result = batch_uploads_collection().insert_one(doc)
            upload_id = str(result.inserted_id)
            inserted_ids.append(result.inserted_id)
            storage_path = _persist_file(upload_id, item["filename"], item["data"])
            batch_uploads_collection().update_one(
                {"_id": result.inserted_id},
                {"$set": {"storage_path": storage_path}},
            )
            doc["_id"] = result.inserted_id
            doc["storage_path"] = storage_path
            created.append(_serialize_upload(doc))
            threading.Thread(
                target=_process_upload,
                args=(upload_id,),
                daemon=True,
                name=f"batch-upload-{upload_id}",
            ).start()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Batch enqueue failed for job_id=%s — rolling back", clean_job_id)
        for oid in inserted_ids:
            try:
                doc = batch_uploads_collection().find_one({"_id": oid})
                if doc:
                    _delete_persisted_file(doc)
                batch_uploads_collection().delete_one({"_id": oid})
            except Exception:  # noqa: BLE001
                logger.exception("Rollback failed for upload %s", oid)
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(status_code=500, detail="Failed to store uploaded files.") from exc

    logger.info(
        "Batch uploads enqueued job_id=%s count=%s owner_id=%s",
        clean_job_id,
        len(created),
        owner_id,
    )
    return created


def list_uploads(*, owner_id: str | None = None, is_admin: bool = False) -> list[dict[str, Any]]:
    query: dict[str, Any] = {}
    if not is_admin:
        query["owner_id"] = str(owner_id or "")
    cursor = batch_uploads_collection().find(query).sort("created_at", -1).limit(200)
    return [_serialize_upload(doc) for doc in cursor]


def list_uploads_for_job(
    *,
    job_id: str,
    owner_id: str,
    is_admin: bool,
    limit: int = 500,
) -> list[dict[str, Any]]:
    """Return uploads for a job, newest first. Raises 404 if job missing/unauthorized."""
    from app.services import batch_service

    job = batch_service.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Batch job not found.")
    if not is_admin and str(job.get("owner_id") or "") != owner_id:
        raise HTTPException(status_code=404, detail="Batch job not found.")

    limit = min(1000, max(1, int(limit or 500)))
    cursor = (
        batch_uploads_collection()
        .find({"job_id": str(job.get("id") or job_id)})
        .sort("created_at", -1)
        .limit(limit)
    )
    return [_serialize_upload(doc) for doc in cursor]


def count_uploads_by_job_ids(job_ids: list[str]) -> dict[str, int]:
    """Return ``{job_id: count}`` for the given job ids."""
    if not job_ids:
        return {}
    pipeline = [
        {"$match": {"job_id": {"$in": [str(jid) for jid in job_ids]}}},
        {"$group": {"_id": "$job_id", "count": {"$sum": 1}}},
    ]
    counts: dict[str, int] = {str(jid): 0 for jid in job_ids}
    for row in batch_uploads_collection().aggregate(pipeline):
        counts[str(row.get("_id") or "")] = int(row.get("count") or 0)
    return counts


def delete_uploads_for_job(job_id: str) -> int:
    """Delete all uploads belonging to a job. Returns deleted count."""
    docs = list(batch_uploads_collection().find({"job_id": str(job_id)}))
    for doc in docs:
        _delete_persisted_file(doc)
    result = batch_uploads_collection().delete_many({"job_id": str(job_id)})
    return int(result.deleted_count or 0)


def get_upload(
    *,
    upload_id: str,
    owner_id: str,
    is_admin: bool,
) -> dict[str, Any]:
    doc = batch_uploads_collection().find_one({"_id": _oid(upload_id)})
    if not doc:
        raise HTTPException(status_code=404, detail="Upload not found.")
    if not is_admin and str(doc.get("owner_id") or "") != owner_id:
        raise HTTPException(status_code=404, detail="Upload not found.")
    return _serialize_upload(doc, include_data=True)


def get_upload_file(
    *,
    upload_id: str,
    owner_id: str,
    is_admin: bool,
) -> tuple[Path, str, str]:
    """Return ``(path, content_type, filename)`` for a stored upload file."""
    doc = batch_uploads_collection().find_one({"_id": _oid(upload_id)})
    if not doc:
        raise HTTPException(status_code=404, detail="Upload not found.")
    if not is_admin and str(doc.get("owner_id") or "") != owner_id:
        raise HTTPException(status_code=404, detail="Upload not found.")
    storage_path = str(doc.get("storage_path") or "").strip()
    path = Path(storage_path) if storage_path else None
    if not path or not path.is_file():
        raise HTTPException(status_code=404, detail="Stored file not available.")
    return (
        path,
        str(doc.get("content_type") or "application/octet-stream"),
        str(doc.get("filename") or path.name),
    )


def retry_upload(*, upload_id: str, owner_id: str, is_admin: bool) -> dict[str, Any]:
    """Re-queue simulated extraction for an upload. Rejects if already in-flight."""
    doc = batch_uploads_collection().find_one({"_id": _oid(upload_id)})
    if not doc:
        raise HTTPException(status_code=404, detail="Upload not found.")
    if not is_admin and str(doc.get("owner_id") or "") != owner_id:
        raise HTTPException(status_code=404, detail="Upload not found.")

    current = str(doc.get("status") or "")
    if current in {STATUS_QUEUED, STATUS_UPLOADED}:
        raise HTTPException(
            status_code=409,
            detail="Upload is already processing. Wait for completion before retrying.",
        )

    lock = _process_lock_for(str(doc["_id"]))
    if lock.locked():
        raise HTTPException(
            status_code=409,
            detail="Upload is already processing. Wait for completion before retrying.",
        )

    batch_uploads_collection().update_one(
        {"_id": doc["_id"]},
        {
            "$set": {
                "status": STATUS_QUEUED,
                "extracted_data": {},
                "error": None,
                "updated_at": _now_iso(),
            }
        },
    )
    threading.Thread(
        target=_process_upload,
        args=(str(doc["_id"]),),
        daemon=True,
        name=f"batch-retry-{doc['_id']}",
    ).start()
    logger.info("Batch upload retry queued upload_id=%s", upload_id)
    refreshed = batch_uploads_collection().find_one({"_id": doc["_id"]}) or doc
    return _serialize_upload(refreshed, include_data=True)


def delete_upload(*, upload_id: str, owner_id: str, is_admin: bool) -> dict[str, Any]:
    doc = batch_uploads_collection().find_one({"_id": _oid(upload_id)})
    if not doc:
        raise HTTPException(status_code=404, detail="Upload not found.")
    if not is_admin and str(doc.get("owner_id") or "") != owner_id:
        raise HTTPException(status_code=404, detail="Upload not found.")
    _delete_persisted_file(doc)
    batch_uploads_collection().delete_one({"_id": doc["_id"]})
    return _serialize_upload(doc)
