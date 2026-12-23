"""Global Document Intelligence analytics over MongoDB extracted_data."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

from app.fields import EXTRACTABLE_FIELDS, FIELD_KEYS
from app.services.extracted_store import list_extracted_records

FIELD_LABELS = {item["key"]: item["label"] for item in EXTRACTABLE_FIELDS}


def _period_cutoff(period: str) -> datetime | None:
    now = datetime.now(timezone.utc)
    if period == "day":
        return now.replace(hour=0, minute=0, second=0, microsecond=0)
    if period == "week":
        return now - timedelta(days=7)
    if period == "month":
        return now - timedelta(days=30)
    return None


def _as_utc(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    return None


def _filter_records(
    period: str,
    *,
    owner_id: str | None = None,
    is_admin: bool = True,
) -> list[dict[str, Any]]:
    cutoff = _period_cutoff(period)
    records = list_extracted_records(owner_id=owner_id, is_admin=is_admin)
    if cutoff is None:
        return records
    filtered = []
    for record in records:
        stamp = _as_utc(record.get("timestamp") or record.get("saved_at"))
        if stamp and stamp >= cutoff:
            filtered.append(record)
    return filtered


def _correction_accuracy(record: dict[str, Any]) -> float:
    ai_data = record.get("ai_data") or {}
    updated = record.get("user_updated_data") or {}
    total = len(FIELD_KEYS)
    if total == 0:
        return 100.0
    corrected = 0
    for key in FIELD_KEYS:
        ai_value = str(ai_data.get(key, "")).strip()
        if key in updated and str(updated.get(key, "")).strip() != ai_value:
            corrected += 1
        elif key not in updated:
            reviewed = record.get("reviewed_fields") or {}
            reviewed_value = str(reviewed.get(key, ai_value)).strip()
            if reviewed_value != ai_value:
                corrected += 1
    return round(((total - corrected) / total) * 100, 2)


def calculate_summary(
    period: str = "all",
    *,
    owner_id: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    records = _filter_records(period, owner_id=owner_id, is_admin=is_admin)
    confidence_sums: dict[str, float] = defaultdict(float)
    confidence_counts: dict[str, int] = defaultdict(int)
    manual_reviews: dict[str, int] = defaultdict(int)
    lowest: dict[str, Any] | None = None

    for record in records:
        ai_data = record.get("ai_data") or {}
        confidences = ai_data.get("field_confidences") or {}
        if not confidences:
            for key in FIELD_KEYS:
                raw = ai_data.get(f"{key}_confidence")
                if raw is not None:
                    confidences[key] = float(raw)

        for key in FIELD_KEYS:
            if key in confidences:
                confidence_sums[key] += float(confidences[key])
                confidence_counts[key] += 1

        updated = record.get("user_updated_data") or {}
        for key, value in updated.items():
            ai_value = str(ai_data.get(key, "")).strip()
            if str(value).strip() != ai_value:
                manual_reviews[key] += 1

        accuracy = _correction_accuracy(record)
        candidate = {
            "pdfName": record.get("pdfName") or record.get("pdf_id"),
            "accuracy": accuracy,
            "pdf_id": record.get("pdf_id"),
        }
        if lowest is None or accuracy < float(lowest["accuracy"]):
            lowest = candidate

    field_confidences = {
        key: round(confidence_sums[key] / confidence_counts[key], 2)
        for key in FIELD_KEYS
        if confidence_counts[key]
    }

    top_review = sorted(manual_reviews.items(), key=lambda item: item[1], reverse=True)[:3]
    top_review_fields = [
        {"key": key, "label": FIELD_LABELS.get(key, key), "count": count}
        for key, count in top_review
    ]

    return {
        "total_pdfs": len(records),
        "field_confidences": field_confidences,
        "top_review_fields": top_review_fields,
        "lowest_accuracy_pdf": lowest,
    }


def calculate_trends(
    period: str = "all",
    *,
    owner_id: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    records = _filter_records(period, owner_id=owner_id, is_admin=is_admin)
    buckets: dict[str, list[float]] = defaultdict(list)

    for record in records:
        stamp = _as_utc(record.get("timestamp") or record.get("saved_at"))
        if not stamp:
            continue
        ai_data = record.get("ai_data") or {}
        accuracy = float(ai_data.get("accuracy") or 0.0)
        # Keep 0-100 scale for charts
        if accuracy <= 1:
            accuracy *= 100
        key = stamp.strftime("%d-%m-%Y")
        buckets[key].append(accuracy)

    trend = []
    for date_key in sorted(
        buckets.keys(),
        key=lambda value: datetime.strptime(value, "%d-%m-%Y"),
    ):
        values = buckets[date_key]
        trend.append(
            {
                "date": date_key,
                "avg_accuracy": round(sum(values) / len(values), 2) if values else 0.0,
            }
        )
    return {"trend": trend}


def list_pdf_details(
    *,
    owner_id: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    records = list_extracted_records(owner_id=owner_id, is_admin=is_admin)
    pdfs = []
    for record in records:
        ai_data = record.get("ai_data") or {}
        confidences = ai_data.get("field_confidences") or {}
        stamp = _as_utc(record.get("timestamp") or record.get("saved_at"))
        accuracy = float(ai_data.get("accuracy") or 0.0)
        if accuracy <= 1:
            accuracy *= 100

        pdfs.append(
            {
                "pdf_id": record.get("pdf_id"),
                "pdfName": record.get("pdfName"),
                "accuracy": round(accuracy, 2),
                "field_confidences": {
                    key: round(float(confidences.get(key, 0.0)), 2)
                    for key in FIELD_KEYS
                },
                "pageCount": record.get("pageCount") or 0,
                "wordCount": record.get("wordCount") or 0,
                "timestamp": stamp.strftime("%d-%m-%Y %H:%M") if stamp else "",
                "correction_accuracy": _correction_accuracy(record),
                "review_count": len(record.get("user_updated_data") or {}),
            }
        )
    return {"pdfs": pdfs}
