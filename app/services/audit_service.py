"""Passive audit trail writer and query helpers.

Failures here must never break business APIs — every write is swallowed.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from app.services.mongo import audit_logs_collection

logger = logging.getLogger(__name__)

MODULE_AUTHENTICATION = "Authentication"
MODULE_ADMIN = "Admin"
MODULE_DOCUMENT_INTELLIGENCE = "Document Intelligence"
MODULE_UNIVERSAL = "Universal Document Intelligence"
MODULE_MULTI_DOC = "Multi Document Q&A"
MODULE_COMPARE = "Compare"
MODULE_PII = "PII & PHI Detector"
MODULE_BATCH = "Batch Processing"

UPLOAD_ACTIONS = frozenset({"UPLOAD", "MULTI_DOC_UPLOAD"})
COMPARE_ACTIONS = frozenset({"COMPARE"})
LOGIN_ACTIONS = frozenset({"LOGIN"})
PII_ACTIONS = frozenset({"PII_SCAN"})
BATCH_ACTIONS = frozenset(
    {
        "BATCH_JOB_CREATED",
        "BATCH_JOB_UPDATED",
        "BATCH_JOB_DELETED",
        "BATCH_JOB_EXECUTED",
    }
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def log_audit_event(
    user_id: str | None,
    user_email: str | None,
    module: str,
    action: str,
    document_name: str | None = None,
    status: str = "SUCCESS",
    details: dict[str, Any] | None = None,
) -> None:
    """Insert an audit row. Never raises — safe to call from any workflow."""
    try:
        doc = {
            "timestamp": _now_iso(),
            "user_id": str(user_id or ""),
            "user_email": str(user_email or ""),
            "module": str(module or ""),
            "action": str(action or ""),
            "document_name": document_name,
            "status": str(status or "SUCCESS"),
            "details": details if isinstance(details, dict) else {},
        }
        audit_logs_collection().insert_one(doc)
    except Exception:  # noqa: BLE001
        logger.exception(
            "Audit log write failed (module=%s action=%s) — continuing without audit",
            module,
            action,
        )


def _serialize_log(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(doc.get("_id") or ""),
        "timestamp": str(doc.get("timestamp") or ""),
        "user_id": str(doc.get("user_id") or ""),
        "user_email": str(doc.get("user_email") or ""),
        "module": str(doc.get("module") or ""),
        "action": str(doc.get("action") or ""),
        "document_name": doc.get("document_name"),
        "status": str(doc.get("status") or ""),
        "details": doc.get("details") if isinstance(doc.get("details"), dict) else {},
    }


def list_audit_logs(
    *,
    page: int = 1,
    limit: int = 20,
    action: str | None = None,
    module: str | None = None,
    user_id: str | None = None,
    is_admin: bool = False,
) -> dict[str, Any]:
    """Paginated audit log listing. Members only see their own events."""
    try:
        page = max(1, int(page or 1))
        limit = min(100, max(1, int(limit or 20)))
        query: dict[str, Any] = {}
        if action and action.strip():
            query["action"] = action.strip()
        if module and module.strip():
            query["module"] = module.strip()
        if not is_admin:
            query["user_id"] = str(user_id or "")

        collection = audit_logs_collection()
        total = collection.count_documents(query)
        cursor = (
            collection.find(query)
            .sort("timestamp", -1)
            .skip((page - 1) * limit)
            .limit(limit)
        )
        items = [_serialize_log(doc) for doc in cursor]
        return {"items": items, "total": int(total)}
    except Exception:  # noqa: BLE001
        logger.exception("Failed to list audit logs")
        return {"items": [], "total": 0}


def audit_summary(
    *,
    user_id: str | None = None,
    is_admin: bool = False,
) -> dict[str, Any]:
    """Aggregate counts for summary cards."""
    empty = {
        "total_events": 0,
        "uploads": 0,
        "comparisons": 0,
        "logins": 0,
        "pii_scans": 0,
    }
    try:
        match: dict[str, Any] = {}
        if not is_admin:
            match["user_id"] = str(user_id or "")

        collection = audit_logs_collection()
        pipeline: list[dict[str, Any]] = []
        if match:
            pipeline.append({"$match": match})
        pipeline.append(
            {
                "$group": {
                    "_id": "$action",
                    "count": {"$sum": 1},
                }
            }
        )
        counts: dict[str, int] = {}
        total = 0
        for row in collection.aggregate(pipeline):
            action_key = str(row.get("_id") or "")
            count = int(row.get("count") or 0)
            counts[action_key] = count
            total += count

        return {
            "total_events": total,
            "uploads": sum(counts.get(a, 0) for a in UPLOAD_ACTIONS),
            "comparisons": sum(counts.get(a, 0) for a in COMPARE_ACTIONS),
            "logins": sum(counts.get(a, 0) for a in LOGIN_ACTIONS),
            "pii_scans": sum(counts.get(a, 0) for a in PII_ACTIONS),
        }
    except Exception:  # noqa: BLE001
        logger.exception("Failed to build audit summary")
        return empty


def ensure_audit_indexes() -> None:
    """Best-effort indexes for listing/filtering. Safe to call on startup."""
    try:
        collection = audit_logs_collection()
        collection.create_index([("timestamp", -1)])
        collection.create_index([("action", 1)])
        collection.create_index([("module", 1)])
        collection.create_index([("user_id", 1), ("timestamp", -1)])
    except Exception:  # noqa: BLE001
        logger.exception("Failed to ensure audit_logs indexes")
