"""Persist and query Document Intelligence extractions/review records."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.fields import FIELD_KEYS
from app.services.mongo import extracted_collection


def _now() -> datetime:
    return datetime.now(timezone.utc)


def build_ai_data(
    fields: dict[str, str],
    field_confidences: dict[str, float],
) -> dict[str, Any]:
    ai_data: dict[str, Any] = {key: fields.get(key, "") for key in FIELD_KEYS}
    confidences = {
        key: float(field_confidences.get(key, 0.0))
        for key in FIELD_KEYS
    }
    values = list(confidences.values())
    accuracy = round(sum(values) / len(values), 2) if values else 0.0
    ai_data["field_confidences"] = confidences
    ai_data["accuracy"] = accuracy
    for key, score in confidences.items():
        ai_data[f"{key}_confidence"] = score
    return ai_data


def diff_updated_fields(
    ai_fields: dict[str, str],
    reviewed_fields: dict[str, str],
) -> dict[str, str]:
    updated: dict[str, str] = {}
    for key in FIELD_KEYS:
        ai_value = str(ai_fields.get(key, "")).strip()
        reviewed = str(reviewed_fields.get(key, "")).strip()
        if reviewed != ai_value:
            updated[key] = reviewed
    return updated


def save_extraction_record(
    payload: dict[str, Any],
    *,
    owner_id: str,
) -> dict[str, Any]:
    collection = extracted_collection()
    doc = {
        "pdf_id": payload["pdf_id"],
        "pdfName": payload["pdfName"],
        "blob_name": payload.get("blob_name", ""),
        "owner_id": owner_id,
        "timestamp": _now(),
        "pageCount": int(payload.get("pageCount") or 0),
        "wordCount": int(payload.get("wordCount") or 0),
        "chunk_count": int(payload.get("chunk_count") or 0),
        "ai_data": payload["ai_data"],
        "user_updated_data": payload.get("user_updated_data") or {},
        "reviewed_fields": payload.get("reviewed_fields") or {},
        "saved_at": _now(),
    }
    collection.update_one(
        {"pdf_id": doc["pdf_id"]},
        {"$set": doc},
        upsert=True,
    )
    return {"ok": True, "pdf_id": doc["pdf_id"]}


def list_extracted_records(
    owner_id: str | None = None,
    is_admin: bool = True,
) -> list[dict[str, Any]]:
    collection = extracted_collection()
    query: dict[str, Any] = {}
    if not is_admin:
        query = {"owner_id": owner_id}
    cursor = collection.find(query, {"_id": 0})
    records = list(cursor)
    records.sort(
        key=lambda item: item.get("timestamp")
        or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )
    return records
