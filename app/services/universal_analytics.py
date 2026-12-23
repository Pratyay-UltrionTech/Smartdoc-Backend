"""Universal Document Intelligence analytics aggregations.

Aggregates the ``universal_extractions`` collection into executive dashboard
payloads. Uses projected fetches + in-process aggregation for Azure Cosmos DB
Mongo API compatibility, structured to mirror aggregation pipeline stages.
"""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

from app.models.document_types import DocumentType
from app.services.mongo import get_db, universal_extractions_collection

logger = logging.getLogger(__name__)

BANKING_TYPES = {
    DocumentType.BANK_STATEMENT.value,
    DocumentType.BANK_PASSBOOK.value,
    DocumentType.TRANSACTION_REPORT.value,
    DocumentType.PAYMENT_VOUCHER.value,
}

TYPE_LABELS = {
    DocumentType.INSURANCE.value: "Insurance",
    DocumentType.BANK_STATEMENT.value: "Bank Statements",
    DocumentType.BANK_PASSBOOK.value: "Passbooks",
    DocumentType.AUDIT_REPORT.value: "Audit Reports",
    DocumentType.PAYMENT_VOUCHER.value: "Payment Vouchers",
    DocumentType.TRANSACTION_REPORT.value: "Transaction Reports",
    DocumentType.HANDWRITTEN.value: "Handwritten Documents",
    DocumentType.GENERIC_DOCUMENT.value: "Generic Documents",
}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return _as_utc(parsed)
        except ValueError:
            return None
    return None


def _parse_period(
    period: str,
    date_from: str | None = None,
    date_to: str | None = None,
) -> tuple[datetime | None, datetime | None]:
    now = _now()
    period = (period or "30d").lower()
    if period in {"today", "day"}:
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        return start, now
    if period in {"7d", "week"}:
        return now - timedelta(days=7), now
    if period in {"30d", "month"}:
        return now - timedelta(days=30), now
    if period == "90d":
        return now - timedelta(days=90), now
    if period == "all":
        return None, None
    if period == "custom":
        start = _as_utc(date_from) if date_from else None
        end = _as_utc(date_to) if date_to else None
        if end and end.hour == 0 and end.minute == 0:
            end = end + timedelta(days=1) - timedelta(microseconds=1)
        return start, end
    return now - timedelta(days=30), now


def _in_range(stamp: datetime | None, start: datetime | None, end: datetime | None) -> bool:
    if stamp is None:
        return start is None and end is None
    if start and stamp < start:
        return False
    if end and stamp > end:
        return False
    return True


def _load_records(
    *,
    period: str = "30d",
    date_from: str | None = None,
    date_to: str | None = None,
    document_type: str | None = None,
    owner_id: str | None = None,
    is_admin: bool = True,
) -> list[dict[str, Any]]:
    start, end = _parse_period(period, date_from, date_to)
    projection = {
        "document_name": 1,
        "document_type": 1,
        "status": 1,
        "confidence": 1,
        "page_count": 1,
        "word_count": 1,
        "created_at": 1,
        "updated_at": 1,
        "quality": 1,
        "script": 1,
        "entities": 1,
        "structured_data": 1,
        "ocr_confidence": 1,
        "processing": 1,
        "cleaned_text": 1,
        "raw_text": 1,
        "key_highlights": 1,
        "owner_id": 1,
    }
    query: dict[str, Any] = {}
    if not is_admin and owner_id:
        query["owner_id"] = owner_id
    try:
        cursor = universal_extractions_collection().find(query, projection)
        records = list(cursor)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed loading universal extractions for analytics: %s", exc)
        return []

    filtered: list[dict[str, Any]] = []
    dtype = (document_type or "").strip().upper() or None
    for record in records:
        if record.get("status") == "failed":
            continue
        if not is_admin and owner_id and str(record.get("owner_id") or "") != owner_id:
            continue
        stamp = _as_utc(record.get("created_at") or record.get("updated_at"))
        if not _in_range(stamp, start, end):
            continue
        if dtype and str(record.get("document_type") or "").upper() != dtype:
            continue
        filtered.append(record)
    return filtered


def _scope_kwargs(
    *,
    owner_id: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    return {"owner_id": owner_id, "is_admin": is_admin}


def _avg(values: list[float]) -> float:
    return round(sum(values) / len(values), 2) if values else 0.0


def _pct_change(current: float, previous: float) -> float | None:
    if previous == 0:
        return 100.0 if current > 0 else None
    return round(((current - previous) / previous) * 100, 1)


def _to_number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value)
    text = re.sub(r"[^\d.\-]", "", text.replace(",", ""))
    if not text or text in {".", "-", "-."}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _transactions(record: dict[str, Any]) -> list[dict[str, Any]]:
    data = record.get("structured_data") or {}
    if not isinstance(data, dict):
        return []
    for key in ("transactions", "entries", "line_items", "rows"):
        value = data.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    return []


def _cleanup_improvement(record: dict[str, Any]) -> float | None:
    raw = str(record.get("raw_text") or "")
    cleaned = str(record.get("cleaned_text") or "")
    if not raw:
        return None
    # Heuristic: reduction in fragmented tokens / increase in avg word length.
    raw_words = [w for w in raw.split() if w]
    clean_words = [w for w in cleaned.split() if w]
    if not raw_words or not clean_words:
        return 0.0
    raw_avg = sum(len(w) for w in raw_words) / len(raw_words)
    clean_avg = sum(len(w) for w in clean_words) / len(clean_words)
    improvement = max(0.0, min(100.0, (clean_avg - raw_avg) / max(raw_avg, 1) * 100 + 15))
    if cleaned and cleaned != raw:
        improvement = max(improvement, 20.0)
    return round(improvement, 2)


def overview_analytics(
    *,
    period: str = "30d",
    date_from: str | None = None,
    date_to: str | None = None,
    document_type: str | None = None,
    owner_id: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    scope = _scope_kwargs(owner_id=owner_id, is_admin=is_admin)
    records = _load_records(
        period=period,
        date_from=date_from,
        date_to=date_to,
        document_type=document_type,
        **scope,
    )
    now = _now()
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    week_start = now - timedelta(days=7)
    month_start = now - timedelta(days=30)

    today = week = month = 0
    confidences: list[float] = []
    pages = 0
    words = 0
    totals_ms: list[float] = []

    for record in records:
        stamp = _as_utc(record.get("created_at"))
        if stamp:
            if stamp >= today_start:
                today += 1
            if stamp >= week_start:
                week += 1
            if stamp >= month_start:
                month += 1
        if record.get("confidence") is not None:
            confidences.append(float(record["confidence"]))
        pages += int(record.get("page_count") or 0)
        words += int(record.get("word_count") or 0)
        processing = record.get("processing") or {}
        if processing.get("total_ms") is not None:
            totals_ms.append(float(processing["total_ms"]))

    # Prior-period trend for total docs (same window length ending at range start).
    start, end = _parse_period(period, date_from, date_to)
    prior_count = 0
    if start and end:
        window = end - start
        prior_start, prior_end = start - window, start
        for record in _load_records(period="all", document_type=document_type, **scope):
            stamp = _as_utc(record.get("created_at"))
            if stamp and prior_start <= stamp < prior_end:
                prior_count += 1

    return {
        "total_documents": len(records),
        "documents_today": today,
        "documents_this_week": week,
        "documents_this_month": month,
        "average_confidence": _avg(confidences),
        "average_processing_ms": _avg(totals_ms),
        "total_pages": pages,
        "total_words": words,
        "trends": {
            "documents": _pct_change(len(records), prior_count),
            "confidence": None,
            "processing_ms": None,
        },
    }


def document_type_analytics(
    *,
    period: str = "30d",
    date_from: str | None = None,
    date_to: str | None = None,
    document_type: str | None = None,
    owner_id: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    records = _load_records(
        period=period,
        date_from=date_from,
        date_to=date_to,
        document_type=document_type,
        owner_id=owner_id,
        is_admin=is_admin,
    )
    counts: Counter[str] = Counter()
    for record in records:
        key = str(record.get("document_type") or DocumentType.GENERIC_DOCUMENT.value)
        counts[key] += 1
    total = sum(counts.values()) or 1
    breakdown = [
        {
            "document_type": key,
            "label": TYPE_LABELS.get(key, key.replace("_", " ").title()),
            "count": count,
            "percentage": round(count / total * 100, 1),
        }
        for key, count in counts.most_common()
    ]
    return {"total": len(records), "breakdown": breakdown}


def confidence_analytics(
    *,
    period: str = "30d",
    date_from: str | None = None,
    date_to: str | None = None,
    document_type: str | None = None,
    owner_id: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    records = _load_records(
        period=period,
        date_from=date_from,
        date_to=date_to,
        document_type=document_type,
        owner_id=owner_id,
        is_admin=is_admin,
    )
    by_type: dict[str, list[float]] = defaultdict(list)
    distribution = {"90-100": 0, "75-89": 0, "50-74": 0, "0-49": 0}
    ranked: list[dict[str, Any]] = []
    trend_buckets: dict[str, list[float]] = defaultdict(list)

    for record in records:
        conf = record.get("confidence")
        if conf is None:
            continue
        score = float(conf)
        dtype = str(record.get("document_type") or "GENERIC_DOCUMENT")
        by_type[dtype].append(score)
        if score >= 90:
            distribution["90-100"] += 1
        elif score >= 75:
            distribution["75-89"] += 1
        elif score >= 50:
            distribution["50-74"] += 1
        else:
            distribution["0-49"] += 1
        ranked.append(
            {
                "id": str(record.get("_id")),
                "document_name": record.get("document_name"),
                "document_type": dtype,
                "confidence": round(score, 2),
            }
        )
        stamp = _as_utc(record.get("created_at"))
        if stamp:
            trend_buckets[stamp.strftime("%Y-%m-%d")].append(score)

    ranked_sorted = sorted(ranked, key=lambda item: item["confidence"], reverse=True)
    avg_by_type = [
        {
            "document_type": key,
            "label": TYPE_LABELS.get(key, key),
            "average_confidence": _avg(values),
            "count": len(values),
        }
        for key, values in sorted(by_type.items(), key=lambda item: _avg(item[1]), reverse=True)
    ]
    trend = [
        {"date": day, "average_confidence": _avg(vals)}
        for day, vals in sorted(trend_buckets.items())
    ]
    return {
        "average_by_type": avg_by_type,
        "distribution": [
            {"bucket": key, "count": value} for key, value in distribution.items()
        ],
        "highest": ranked_sorted[:8],
        "lowest": list(reversed(ranked_sorted[-8:])) if ranked_sorted else [],
        "trend": trend,
    }


def processing_analytics(
    *,
    period: str = "30d",
    date_from: str | None = None,
    date_to: str | None = None,
    document_type: str | None = None,
    owner_id: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    records = _load_records(
        period=period,
        date_from=date_from,
        date_to=date_to,
        document_type=document_type,
        owner_id=owner_id,
        is_admin=is_admin,
    )
    ocr_ms: list[float] = []
    ai_ms: list[float] = []
    total_ms: list[float] = []
    ranked: list[dict[str, Any]] = []
    volume: dict[str, int] = defaultdict(int)

    for record in records:
        processing = record.get("processing") or {}
        ocr = processing.get("ocr_ms")
        ai = processing.get("ai_ms")
        total = processing.get("total_ms")
        if ocr is not None:
            ocr_ms.append(float(ocr))
        if ai is not None:
            ai_ms.append(float(ai))
        if total is not None:
            total_ms.append(float(total))
            ranked.append(
                {
                    "id": str(record.get("_id")),
                    "document_name": record.get("document_name"),
                    "total_ms": float(total),
                    "ocr_ms": float(ocr or 0),
                    "ai_ms": float(ai or 0),
                }
            )
        stamp = _as_utc(record.get("created_at"))
        if stamp:
            volume[stamp.strftime("%Y-%m-%d")] += 1

    ranked_sorted = sorted(ranked, key=lambda item: item["total_ms"])
    return {
        "average_ocr_ms": _avg(ocr_ms),
        "average_ai_ms": _avg(ai_ms),
        "average_total_ms": _avg(total_ms),
        "fastest": ranked_sorted[:8],
        "slowest": list(reversed(ranked_sorted[-8:])) if ranked_sorted else [],
        "volume_trend": [
            {"date": day, "count": volume[day]} for day in sorted(volume.keys())
        ],
    }


def banking_analytics(
    *,
    period: str = "30d",
    date_from: str | None = None,
    date_to: str | None = None,
    document_type: str | None = None,
    owner_id: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    records = _load_records(
        period=period,
        date_from=date_from,
        date_to=date_to,
        document_type=document_type,
        owner_id=owner_id,
        is_admin=is_admin,
    )
    banking_docs = [
        record
        for record in records
        if str(record.get("document_type") or "") in BANKING_TYPES
        or _transactions(record)
    ]
    debits: list[float] = []
    credits: list[float] = []
    amounts: list[float] = []
    monthly: dict[str, dict[str, float]] = defaultdict(
        lambda: {"debit": 0.0, "credit": 0.0, "count": 0.0}
    )
    volume_trend: dict[str, int] = defaultdict(int)

    for record in banking_docs:
        stamp = _as_utc(record.get("created_at"))
        month_key = stamp.strftime("%Y-%m") if stamp else "unknown"
        day_key = stamp.strftime("%Y-%m-%d") if stamp else None
        txns = _transactions(record)
        if day_key:
            volume_trend[day_key] += len(txns) or 1
        if not txns:
            # voucher-style amount
            data = record.get("structured_data") or {}
            amount = _to_number(data.get("amount") if isinstance(data, dict) else None)
            if amount is not None:
                amounts.append(abs(amount))
                monthly[month_key]["debit"] += abs(amount)
                monthly[month_key]["count"] += 1
            continue
        for txn in txns:
            debit = _to_number(txn.get("debit") or txn.get("withdrawal") or txn.get("dr"))
            credit = _to_number(txn.get("credit") or txn.get("deposit") or txn.get("cr"))
            amount = _to_number(txn.get("amount"))
            if debit is not None:
                debits.append(abs(debit))
                amounts.append(abs(debit))
                monthly[month_key]["debit"] += abs(debit)
            if credit is not None:
                credits.append(abs(credit))
                amounts.append(abs(credit))
                monthly[month_key]["credit"] += abs(credit)
            if amount is not None and debit is None and credit is None:
                amounts.append(abs(amount))
                monthly[month_key]["debit"] += abs(amount)
            monthly[month_key]["count"] += 1

    return {
        "banking_documents": len(banking_docs),
        "total_transactions": int(sum(item["count"] for item in monthly.values()))
        if monthly
        else len(amounts),
        "total_debit": round(sum(debits), 2),
        "total_credit": round(sum(credits), 2),
        "average_transaction_value": _avg(amounts),
        "largest_transaction": round(max(amounts), 2) if amounts else 0.0,
        "smallest_transaction": round(min(amounts), 2) if amounts else 0.0,
        "volume_trend": [
            {"date": day, "count": volume_trend[day]} for day in sorted(volume_trend.keys())
        ],
        "monthly_breakdown": [
            {
                "month": month,
                "debit": round(values["debit"], 2),
                "credit": round(values["credit"], 2),
                "transactions": int(values["count"]),
            }
            for month, values in sorted(monthly.items())
        ],
    }


def handwritten_analytics(
    *,
    period: str = "30d",
    date_from: str | None = None,
    date_to: str | None = None,
    document_type: str | None = None,
    owner_id: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    records = _load_records(
        period=period,
        date_from=date_from,
        date_to=date_to,
        document_type=document_type,
        owner_id=owner_id,
        is_admin=is_admin,
    )
    handwritten = []
    for record in records:
        script = record.get("script") or {}
        quality = record.get("quality") or {}
        is_hw = (
            str(record.get("document_type") or "") == DocumentType.HANDWRITTEN.value
            or str(script.get("script_type") or "") in {"HANDWRITTEN", "MIXED"}
            or bool(quality.get("handwriting_detected"))
        )
        if is_hw:
            handwritten.append(record)

    readability: list[float] = []
    ocr_conf: list[float] = []
    cleanup: list[float] = []
    quality_dist = {"90-100": 0, "75-89": 0, "50-74": 0, "0-49": 0}

    for record in handwritten:
        quality = record.get("quality") or {}
        score = float(quality.get("readability_score") or quality.get("quality_score") or 0)
        readability.append(float(quality.get("readability_score") or 0))
        if record.get("ocr_confidence") is not None:
            ocr_conf.append(float(record["ocr_confidence"]))
        improvement = _cleanup_improvement(record)
        if improvement is not None:
            cleanup.append(improvement)
        if score >= 90:
            quality_dist["90-100"] += 1
        elif score >= 75:
            quality_dist["75-89"] += 1
        elif score >= 50:
            quality_dist["50-74"] += 1
        else:
            quality_dist["0-49"] += 1

    return {
        "total_handwritten": len(handwritten),
        "average_readability": _avg(readability),
        "average_ocr_confidence": _avg(ocr_conf),
        "average_cleanup_improvement": _avg(cleanup),
        "quality_distribution": [
            {"bucket": key, "count": value} for key, value in quality_dist.items()
        ],
    }


def entity_analytics(
    *,
    period: str = "30d",
    date_from: str | None = None,
    date_to: str | None = None,
    document_type: str | None = None,
    owner_id: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    records = _load_records(
        period=period,
        date_from=date_from,
        date_to=date_to,
        document_type=document_type,
        owner_id=owner_id,
        is_admin=is_admin,
    )
    by_type: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        for entity in record.get("entities") or []:
            if not isinstance(entity, dict):
                continue
            text = str(entity.get("text") or "").strip()
            etype = str(entity.get("type") or "OTHER").upper()
            if not text:
                continue
            by_type[etype][text] += 1

    def top_for(*types: str, limit: int = 8) -> list[dict[str, Any]]:
        counter: Counter[str] = Counter()
        for etype in types:
            counter.update(by_type.get(etype, Counter()))
        return [{"text": text, "count": count} for text, count in counter.most_common(limit)]

    frequency = [
        {"type": etype, "count": sum(counter.values())}
        for etype, counter in sorted(
            by_type.items(), key=lambda item: sum(item[1].values()), reverse=True
        )
    ]
    return {
        "most_common_names": top_for("NAME"),
        "most_common_organizations": top_for("ORGANIZATION"),
        "most_common_dates": top_for("DATE"),
        "most_common_amounts": top_for("AMOUNT"),
        "most_common_locations": top_for("ADDRESS", "LOCATION"),
        "frequency": frequency,
    }


def quality_analytics(
    *,
    period: str = "30d",
    date_from: str | None = None,
    date_to: str | None = None,
    document_type: str | None = None,
    owner_id: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    records = _load_records(
        period=period,
        date_from=date_from,
        date_to=date_to,
        document_type=document_type,
        owner_id=owner_id,
        is_admin=is_admin,
    )
    quality_scores: list[float] = []
    readability_scores: list[float] = []
    blur_buckets = {"sharp": 0, "ok": 0, "blurry": 0}
    rotation_count = 0
    trend: dict[str, list[float]] = defaultdict(list)

    for record in records:
        quality = record.get("quality") or {}
        if not quality:
            continue
        q = float(quality.get("quality_score") or 0)
        r = float(quality.get("readability_score") or 0)
        blur = float(quality.get("blur_score") or 0)
        quality_scores.append(q)
        readability_scores.append(r)
        if quality.get("rotation_detected"):
            rotation_count += 1
        if blur >= 75:
            blur_buckets["sharp"] += 1
        elif blur >= 45:
            blur_buckets["ok"] += 1
        else:
            blur_buckets["blurry"] += 1
        stamp = _as_utc(record.get("created_at"))
        if stamp:
            trend[stamp.strftime("%Y-%m-%d")].append(q)

    return {
        "average_quality": _avg(quality_scores),
        "average_readability": _avg(readability_scores),
        "blur_distribution": [
            {"bucket": key, "count": value} for key, value in blur_buckets.items()
        ],
        "rotation_detection_count": rotation_count,
        "quality_trend": [
            {"date": day, "average_quality": _avg(vals)}
            for day, vals in sorted(trend.items())
        ],
    }


def activity_feed(
    *,
    period: str = "30d",
    date_from: str | None = None,
    date_to: str | None = None,
    document_type: str | None = None,
    owner_id: str | None = None,
    is_admin: bool = True,
    limit: int = 40,
) -> dict[str, Any]:
    records = _load_records(
        period=period,
        date_from=date_from,
        date_to=date_to,
        document_type=document_type,
        owner_id=owner_id,
        is_admin=is_admin,
    )
    events: list[dict[str, Any]] = []

    for record in records:
        stamp = _as_utc(record.get("created_at")) or _now()
        name = record.get("document_name") or "document"
        dtype = record.get("document_type")
        events.append(
            {
                "event": "document_uploaded",
                "label": "Document Uploaded",
                "detail": name,
                "timestamp": stamp.isoformat(),
            }
        )
        if dtype:
            events.append(
                {
                    "event": "document_type_detected",
                    "label": "Document Type Detected",
                    "detail": f"{name} → {TYPE_LABELS.get(str(dtype), dtype)}",
                    "timestamp": stamp.isoformat(),
                }
            )
        if record.get("status") == "completed" or record.get("structured_data"):
            events.append(
                {
                    "event": "extraction_completed",
                    "label": "Extraction Completed",
                    "detail": name,
                    "timestamp": (
                        _as_utc(record.get("updated_at")) or stamp
                    ).isoformat(),
                }
            )

    # Merge optional client-logged activities.
    try:
        start, end = _parse_period(period, date_from, date_to)
        for item in get_db()["universal_activity"].find({}).limit(200):
            stamp = _as_utc(item.get("timestamp"))
            if not _in_range(stamp, start, end):
                continue
            events.append(
                {
                    "event": item.get("event") or "activity",
                    "label": item.get("label") or str(item.get("event") or "Activity"),
                    "detail": item.get("detail") or "",
                    "timestamp": (stamp or _now()).isoformat(),
                }
            )
    except Exception:  # noqa: BLE001
        pass

    events.sort(key=lambda item: item["timestamp"], reverse=True)
    return {"items": events[:limit]}


def log_activity(*, event: str, label: str, detail: str = "") -> dict[str, Any]:
    doc = {
        "event": event,
        "label": label,
        "detail": detail,
        "timestamp": _now(),
    }
    try:
        get_db()["universal_activity"].insert_one(doc)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Unable to log universal activity: %s", exc)
    return {"ok": True, **{k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in doc.items()}}


def export_bundle(
    *,
    period: str = "30d",
    date_from: str | None = None,
    date_to: str | None = None,
    document_type: str | None = None,
    owner_id: str | None = None,
    is_admin: bool = True,
) -> dict[str, Any]:
    """Full analytics snapshot for CSV / Excel / JSON / PDF exports."""
    params = {
        "period": period,
        "date_from": date_from,
        "date_to": date_to,
        "document_type": document_type,
        "owner_id": owner_id,
        "is_admin": is_admin,
    }
    return {
        "generated_at": _now().isoformat(),
        "filters": {
            "period": period,
            "date_from": date_from,
            "date_to": date_to,
            "document_type": document_type,
        },
        "overview": overview_analytics(**params),
        "document_types": document_type_analytics(**params),
        "confidence": confidence_analytics(**params),
        "processing": processing_analytics(**params),
        "banking": banking_analytics(**params),
        "handwritten": handwritten_analytics(**params),
        "entities": entity_analytics(**params),
        "quality": quality_analytics(**params),
        "activity": activity_feed(**params),
    }
