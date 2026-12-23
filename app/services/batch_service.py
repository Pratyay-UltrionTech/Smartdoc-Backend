"""Batch Processing domain service — jobs + simulated run history.

Isolated from Document Intelligence / Universal DI / Q&A / Compare pipelines.
"""

from __future__ import annotations

import logging
import random
import re
from datetime import datetime, timezone
from typing import Any

from bson import ObjectId
from fastapi import HTTPException

from app.services.mongo import batch_job_runs_collection, batch_jobs_collection

logger = logging.getLogger(__name__)

DOCUMENT_TYPES = frozenset({"Insurance", "Bank Statement", "Audit Report", "Generic"})
FREQUENCIES = frozenset({"daily", "weekly", "monthly"})
TIME_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _serialize_job(doc: dict[str, Any], *, uploaded_document_count: int = 0) -> dict[str, Any]:
    return {
        "id": str(doc.get("_id") or ""),
        "name": str(doc.get("name") or ""),
        "document_type": str(doc.get("document_type") or ""),
        "frequency": str(doc.get("frequency") or ""),
        "time": str(doc.get("time") or ""),
        "enabled": bool(doc.get("enabled", True)),
        "uploaded_document_count": int(uploaded_document_count or 0),
        "created_by": str(doc.get("created_by") or ""),
        "owner_id": str(doc.get("owner_id") or ""),
        "created_at": str(doc.get("created_at") or ""),
        "updated_at": str(doc.get("updated_at") or ""),
    }


def _serialize_run(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(doc.get("_id") or ""),
        "job_id": str(doc.get("job_id") or ""),
        "job_name": str(doc.get("job_name") or ""),
        "run_time": str(doc.get("run_time") or ""),
        "status": str(doc.get("status") or ""),
        "documents_processed": int(doc.get("documents_processed") or 0),
        "duration_seconds": int(doc.get("duration_seconds") or 0),
        "triggered_by": str(doc.get("triggered_by") or "scheduler"),
        "created_by": str(doc.get("created_by") or ""),
    }


def _validate_job_fields(
    *,
    name: str,
    document_type: str,
    frequency: str,
    time: str,
) -> tuple[str, str, str, str]:
    clean_name = (name or "").strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Job name is required.")
    if len(clean_name) > 120:
        raise HTTPException(status_code=400, detail="Job name must be 120 characters or fewer.")

    clean_type = (document_type or "").strip()
    if clean_type not in DOCUMENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid document_type. Allowed: {', '.join(sorted(DOCUMENT_TYPES))}",
        )

    clean_freq = (frequency or "").strip().lower()
    if clean_freq not in FREQUENCIES:
        raise HTTPException(
            status_code=400,
            detail="Invalid frequency. Allowed: daily, weekly, monthly.",
        )

    clean_time = (time or "").strip()
    if not TIME_RE.match(clean_time):
        raise HTTPException(status_code=400, detail="time must be HH:MM in 24-hour format.")

    return clean_name, clean_type, clean_freq, clean_time


def _oid(job_id: str) -> ObjectId:
    try:
        return ObjectId(job_id)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="Invalid job id.") from exc


def ensure_batch_indexes() -> None:
    try:
        batch_jobs_collection().create_index([("created_at", -1)])
        batch_jobs_collection().create_index([("owner_id", 1), ("created_at", -1)])
        batch_job_runs_collection().create_index([("run_time", -1)])
        batch_job_runs_collection().create_index([("job_id", 1), ("run_time", -1)])
    except Exception:  # noqa: BLE001
        logger.exception("Failed to ensure batch indexes")


def create_job(
    *,
    name: str,
    document_type: str,
    frequency: str,
    time: str,
    enabled: bool,
    created_by: str,
    owner_id: str,
) -> dict[str, Any]:
    clean_name, clean_type, clean_freq, clean_time = _validate_job_fields(
        name=name,
        document_type=document_type,
        frequency=frequency,
        time=time,
    )
    now = _now_iso()
    doc = {
        "name": clean_name,
        "document_type": clean_type,
        "frequency": clean_freq,
        "time": clean_time,
        "enabled": bool(enabled),
        "created_by": created_by,
        "owner_id": owner_id,
        "created_at": now,
        "updated_at": now,
    }
    result = batch_jobs_collection().insert_one(doc)
    doc["_id"] = result.inserted_id
    return _serialize_job(doc, uploaded_document_count=0)


def list_jobs(*, owner_id: str | None = None, is_admin: bool = False) -> list[dict[str, Any]]:
    from app.services.batch_upload_service import count_uploads_by_job_ids

    query: dict[str, Any] = {}
    if not is_admin:
        query["owner_id"] = str(owner_id or "")
    docs = list(batch_jobs_collection().find(query).sort("created_at", -1))
    job_ids = [str(doc["_id"]) for doc in docs]
    counts = count_uploads_by_job_ids(job_ids)
    return [
        _serialize_job(doc, uploaded_document_count=counts.get(str(doc["_id"]), 0))
        for doc in docs
    ]


def get_job(job_id: str) -> dict[str, Any] | None:
    from app.services.batch_upload_service import count_uploads_by_job_ids

    doc = batch_jobs_collection().find_one({"_id": _oid(job_id)})
    if not doc:
        return None
    job_key = str(doc["_id"])
    counts = count_uploads_by_job_ids([job_key])
    return _serialize_job(doc, uploaded_document_count=counts.get(job_key, 0))


def get_job_raw(job_id: str) -> dict[str, Any] | None:
    return batch_jobs_collection().find_one({"_id": _oid(job_id)})


def list_enabled_jobs() -> list[dict[str, Any]]:
    cursor = batch_jobs_collection().find({"enabled": True})
    return [_serialize_job(doc) for doc in cursor]


def update_job(
    *,
    job_id: str,
    name: str | None = None,
    document_type: str | None = None,
    frequency: str | None = None,
    time: str | None = None,
    enabled: bool | None = None,
    actor_id: str,
    is_admin: bool,
) -> dict[str, Any]:
    existing = get_job_raw(job_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Batch job not found.")
    if not is_admin and str(existing.get("owner_id") or "") != actor_id:
        raise HTTPException(status_code=404, detail="Batch job not found.")

    next_name = name if name is not None else str(existing.get("name") or "")
    next_type = document_type if document_type is not None else str(existing.get("document_type") or "")
    next_freq = frequency if frequency is not None else str(existing.get("frequency") or "")
    next_time = time if time is not None else str(existing.get("time") or "")
    clean_name, clean_type, clean_freq, clean_time = _validate_job_fields(
        name=next_name,
        document_type=next_type,
        frequency=next_freq,
        time=next_time,
    )

    updates: dict[str, Any] = {
        "name": clean_name,
        "document_type": clean_type,
        "frequency": clean_freq,
        "time": clean_time,
        "updated_at": _now_iso(),
    }
    if enabled is not None:
        updates["enabled"] = bool(enabled)

    batch_jobs_collection().update_one({"_id": existing["_id"]}, {"$set": updates})
    updated = batch_jobs_collection().find_one({"_id": existing["_id"]})
    from app.services.batch_upload_service import count_uploads_by_job_ids

    job_key = str(existing["_id"])
    counts = count_uploads_by_job_ids([job_key])
    return _serialize_job(
        updated or {**existing, **updates},
        uploaded_document_count=counts.get(job_key, 0),
    )


def delete_job(*, job_id: str, actor_id: str, is_admin: bool) -> dict[str, Any]:
    from app.services.batch_upload_service import count_uploads_by_job_ids, delete_uploads_for_job

    existing = get_job_raw(job_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Batch job not found.")
    if not is_admin and str(existing.get("owner_id") or "") != actor_id:
        raise HTTPException(status_code=404, detail="Batch job not found.")

    job_key = str(existing["_id"])
    counts = count_uploads_by_job_ids([job_key])
    serialized = _serialize_job(existing, uploaded_document_count=counts.get(job_key, 0))

    # Cascade: remove child uploads and run history so nothing is orphaned.
    delete_uploads_for_job(job_key)
    batch_job_runs_collection().delete_many({"job_id": job_key})
    batch_jobs_collection().delete_one({"_id": existing["_id"]})
    return serialized


def execute_job(
    *,
    job: dict[str, Any],
    triggered_by: str = "scheduler",
    actor_email: str = "scheduler",
) -> dict[str, Any]:
    """Simulate enterprise batch processing for demo visibility."""
    documents_processed = random.randint(5, 50)
    duration_seconds = random.randint(3, 30)
    # Mostly success for demos; rare failure for realism.
    status = "SUCCESS" if random.random() > 0.08 else "FAILURE"
    if status == "FAILURE":
        documents_processed = random.randint(0, max(1, documents_processed // 3))

    run_doc = {
        "job_id": str(job.get("id") or job.get("_id") or ""),
        "job_name": str(job.get("name") or ""),
        "run_time": _now_iso(),
        "status": status,
        "documents_processed": documents_processed,
        "duration_seconds": duration_seconds,
        "triggered_by": triggered_by,
        "created_by": actor_email,
    }
    result = batch_job_runs_collection().insert_one(run_doc)
    run_doc["_id"] = result.inserted_id
    logger.info(
        "Batch job executed job_id=%s status=%s triggered_by=%s docs=%s",
        run_doc["job_id"],
        status,
        triggered_by,
        documents_processed,
    )
    return _serialize_run(run_doc)


def list_runs(
    *,
    limit: int = 100,
    owner_id: str | None = None,
    is_admin: bool = False,
) -> list[dict[str, Any]]:
    limit = min(200, max(1, int(limit or 100)))
    query: dict[str, Any] = {}
    if not is_admin:
        # Restrict to runs of jobs owned by the member.
        owned_ids = [
            str(doc["_id"])
            for doc in batch_jobs_collection().find({"owner_id": str(owner_id or "")}, {"_id": 1})
        ]
        # Also include historical runs if job was deleted? Keep empty set if none.
        query["job_id"] = {"$in": owned_ids}
        # Plus runs created by this user for deleted jobs / run-now
        # Simpler: filter by created_by email is unreliable; use job ownership only.

    cursor = batch_job_runs_collection().find(query).sort("run_time", -1).limit(limit)
    return [_serialize_run(doc) for doc in cursor]


def batch_dashboard(*, owner_id: str | None = None, is_admin: bool = False) -> dict[str, Any]:
    jobs = list_jobs(owner_id=owner_id, is_admin=is_admin)
    runs = list_runs(limit=200, owner_id=owner_id, is_admin=is_admin)
    successful = sum(1 for run in runs if run["status"] == "SUCCESS")
    failed = sum(1 for run in runs if run["status"] != "SUCCESS")
    docs = sum(int(run["documents_processed"] or 0) for run in runs)
    return {
        "configured_jobs": len(jobs),
        "successful_runs": successful,
        "failed_runs": failed,
        "documents_processed": docs,
    }
