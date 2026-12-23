"""Per-company Azure resource usage and estimated cost tracking."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from bson import BSON, ObjectId

from app.services.mongo import (
    approvals_collection,
    companies_collection,
    dms_files_collection,
    dms_folders_collection,
    dms_projects_collection,
    rbac_collection,
    usage_logs_collection,
    users_collection,
    workflows_collection,
)

logger = logging.getLogger(__name__)

# Estimated Azure retail rates (USD)
RATE_CHAT_PROMPT_PER_1M = 2.50
RATE_CHAT_COMPLETION_PER_1M = 10.00
RATE_EMBEDDING_PER_1M = 0.02
RATE_OCR_PER_PAGE = 0.01  # $10 / 1,000 pages (Document Intelligence Layout)
RATE_SEARCH_PER_QUERY = 0.001
RATE_SEARCH_PER_CHUNK_MONTH = 0.0005
RATE_BLOB_PER_GB_MONTH = 0.02
RATE_MONGO_PER_GB_MONTH = 0.25


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: Any) -> str | None:
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value) if value else None


def record_usage(
    *,
    company_id: str | None,
    category: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    total_tokens: int = 0,
    pages: int = 0,
    queries: int = 0,
    project_id: str = "",
    folder_id: str = "",
    file_id: str = "",
    detail: str = "",
) -> None:
    """Persist a single usage event. Failures are logged and never break the main flow."""
    if not company_id:
        return
    try:
        total = total_tokens or (prompt_tokens + completion_tokens)
        cost = 0.0
        if category in ("ai_extraction", "ai_chat"):
            cost = (
                (prompt_tokens / 1_000_000) * RATE_CHAT_PROMPT_PER_1M
                + (completion_tokens / 1_000_000) * RATE_CHAT_COMPLETION_PER_1M
            )
        elif category == "embedding":
            cost = (total / 1_000_000) * RATE_EMBEDDING_PER_1M
        elif category == "ocr":
            cost = max(pages, 1) * RATE_OCR_PER_PAGE
        elif category == "search":
            cost = max(queries, 1) * RATE_SEARCH_PER_QUERY

        usage_logs_collection().insert_one(
            {
                "company_id": str(company_id),
                "category": category,
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": int(completion_tokens),
                "total_tokens": int(total),
                "pages": int(pages),
                "queries": int(queries),
                "project_id": project_id,
                "folder_id": folder_id,
                "file_id": file_id,
                "detail": detail[:200],
                "estimated_cost_usd": round(cost, 6),
                "created_at": _now(),
            }
        )
    except Exception:  # noqa: BLE001
        logger.exception("Failed to record usage event (%s) for company %s", category, company_id)


def _estimated_collection_bytes(collection: Any) -> tuple[int, int]:
    """Size estimate from a small sample so the admin overview does not scan every document."""
    try:
        count = int(collection.estimated_document_count())
    except Exception:  # noqa: BLE001
        count = int(collection.count_documents({}))
    if count <= 0:
        return 0, 0
    sample = list(collection.find({}, limit=20, max_time_ms=8000))
    if not sample:
        return count, count * 512
    sampled = 0
    for doc in sample:
        try:
            sampled += len(BSON.encode(doc))
        except Exception:  # noqa: BLE001
            sampled += 512
    return count, int((sampled / len(sample)) * count)


def _collection_bytes(collection: Any, query: dict[str, Any]) -> tuple[int, int]:
    count = 0
    total_bytes = 0
    for doc in collection.find(query):
        count += 1
        try:
            total_bytes += len(BSON.encode(doc))
        except Exception:  # noqa: BLE001
            total_bytes += 512
    return count, total_bytes



def _as_utc(value: Any) -> datetime | None:
    if not isinstance(value, datetime):
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _range_query(start: datetime | None, end: datetime | None) -> dict[str, Any]:
    cond: dict[str, Any] = {}
    if start:
        cond["$gte"] = start
    if end:
        cond["$lt"] = end
    return {"created_at": cond} if cond else {}


def _top(items: dict[str, float], limit: int = 8) -> list[dict[str, Any]]:
    ordered = sorted(((k, v) for k, v in items.items() if v > 0), key=lambda kv: kv[1], reverse=True)
    head = ordered[:limit]
    rest = sum(v for _, v in ordered[limit:])
    result = [{"name": k, "value": round(v, 6)} for k, v in head]
    if rest > 0:
        result.append({"name": "Other", "value": round(rest, 6)})
    return result


def _bucket_key(dt: datetime, monthly: bool) -> str:
    return dt.strftime("%Y-%m") if monthly else dt.strftime("%Y-%m-%d")


def _bucket_keys(start: datetime, end: datetime, monthly: bool) -> list[str]:
    keys: list[str] = []
    cursor = start.replace(hour=0, minute=0, second=0, microsecond=0)
    if monthly:
        cursor = cursor.replace(day=1)
    while cursor < end:
        keys.append(_bucket_key(cursor, monthly))
        if monthly:
            cursor = cursor.replace(year=cursor.year + 1, month=1) if cursor.month == 12 else cursor.replace(month=cursor.month + 1)
        else:
            cursor += timedelta(days=1)
    return keys


def get_workspace_overview(company_id: str) -> dict[str, Any]:
    """Company-scoped DMS totals for the client-admin home page."""
    from app.services.companies import get_company_detail

    company = get_company_detail(company_id)
    query = {"company_id": company_id}

    projects_list = list(
        dms_projects_collection().find(query, {"name": 1, "description": 1, "created_at": 1})
    )
    projects_list.sort(key=lambda p: str(p.get("created_at") or ""), reverse=True)
    project_ids = [str(p["_id"]) for p in projects_list]

    folder_counts: dict[str, int] = {pid: 0 for pid in project_ids}
    total_folders = 0
    for folder in dms_folders_collection().find(query, {"project_id": 1}):
        total_folders += 1
        pid = str(folder.get("project_id") or "")
        if pid in folder_counts:
            folder_counts[pid] += 1

    file_counts: dict[str, int] = {pid: 0 for pid in project_ids}
    file_bytes: dict[str, int] = {pid: 0 for pid in project_ids}
    total_files = 0
    total_bytes = 0
    for file_doc in dms_files_collection().find(
        query,
        {"project_id": 1, "size_bytes": 1, "versions.size_bytes": 1},
    ):
        total_files += 1
        versions = file_doc.get("versions")
        if isinstance(versions, list) and versions:
            size = sum(int(v.get("size_bytes") or 0) for v in versions)
        else:
            size = int(file_doc.get("size_bytes") or 0)
        total_bytes += size
        pid = str(file_doc.get("project_id") or "")
        if pid in file_counts:
            file_counts[pid] += 1
            file_bytes[pid] += size

    total_members = users_collection().count_documents(query)
    active_members = users_collection().count_documents({**query, "is_active": {"$ne": False}})
    total_workflows = workflows_collection().count_documents(query)
    total_approvals = approvals_collection().count_documents(query)
    pending_approvals = approvals_collection().count_documents({**query, "status": "pending"})

    project_rows = [
        {
            "id": str(p["_id"]),
            "name": str(p.get("name") or "Untitled"),
            "folders": folder_counts.get(str(p["_id"]), 0),
            "files": file_counts.get(str(p["_id"]), 0),
            "storage_bytes": file_bytes.get(str(p["_id"]), 0),
        }
        for p in projects_list[:10]
    ]

    return {
        "company": {"id": company["id"], "name": company["name"]},
        "projects": len(projects_list),
        "folders": total_folders,
        "files": total_files,
        "storage_bytes": total_bytes,
        "members": {"total": total_members, "active": active_members},
        "workflows": total_workflows,
        "approvals": {"total": total_approvals, "pending": pending_approvals},
        "project_rows": project_rows,
    }


def get_platform_overview() -> dict[str, Any]:
    """Cross-company DMS totals for the super-admin home page."""
    from app.services.companies import list_companies

    companies = list_companies()
    company_ids = [str(item["id"]) for item in companies]

    usage = {
        "ai_calls": 0,
        "ai_tokens": 0,
        "ai_cost": 0.0,
        "ocr_calls": 0,
        "ocr_pages": 0,
        "ocr_cost": 0.0,
        "search_queries": 0,
        "search_cost": 0.0,
    }
    per_company: dict[str, dict[str, float]] = {
        cid: {"files": 0, "bytes": 0, "chunks": 0, "events": 0, "cost": 0.0}
        for cid in company_ids
    }

    def company_bucket(company_id: Any) -> dict[str, float] | None:
        key = str(company_id or "")
        return per_company.get(key)

    for log in usage_logs_collection().find(
        {},
        {
            "company_id": 1,
            "category": 1,
            "estimated_cost_usd": 1,
            "total_tokens": 1,
            "pages": 1,
            "queries": 1,
        },
    ):
        cat = str(log.get("category") or "")
        cost = float(log.get("estimated_cost_usd") or 0.0)
        bucket = company_bucket(log.get("company_id"))
        if cat in ("ai_extraction", "ai_chat", "embedding"):
            usage["ai_calls"] += 1
            usage["ai_tokens"] += int(log.get("total_tokens") or 0)
            usage["ai_cost"] += cost
        elif cat == "ocr":
            usage["ocr_calls"] += 1
            usage["ocr_pages"] += int(log.get("pages") or 1)
            usage["ocr_cost"] += cost
        elif cat == "search":
            queries = int(log.get("queries") or 1)
            usage["search_queries"] += queries
            usage["search_cost"] += cost
        else:
            continue
        if bucket is not None:
            bucket["events"] += 1
            bucket["cost"] += cost

    total_files = 0
    total_versions = 0
    blob_bytes = 0
    indexed_chunks = 0
    indexed_files = 0
    for file_doc in dms_files_collection().find(
        {},
        {
            "company_id": 1,
            "size_bytes": 1,
            "versions.size_bytes": 1,
            "ai_extraction.status": 1,
            "ai_extraction.chunk_count": 1,
        },
    ):
        versions = file_doc.get("versions")
        if isinstance(versions, list) and versions:
            version_count = len(versions)
            size = sum(int(v.get("size_bytes") or 0) for v in versions)
        else:
            version_count = 1
            size = int(file_doc.get("size_bytes") or 0)
        chunks = 0
        extraction = file_doc.get("ai_extraction") or {}
        if extraction.get("status") == "completed":
            indexed_files += 1
            chunks = int(extraction.get("chunk_count") or 0)
            indexed_chunks += chunks
        total_files += 1
        total_versions += version_count
        blob_bytes += size
        bucket = company_bucket(file_doc.get("company_id"))
        if bucket is not None:
            bucket["files"] += 1
            bucket["bytes"] += size
            bucket["chunks"] += chunks

    blob_cost = (blob_bytes / (1024**3)) * RATE_BLOB_PER_GB_MONTH
    chunk_cost = indexed_chunks * RATE_SEARCH_PER_CHUNK_MONTH
    vector_cost = usage["search_cost"] + chunk_cost

    mongo_collections = (
        ("Users", users_collection()),
        ("Projects", dms_projects_collection()),
        ("Folders", dms_folders_collection()),
        ("Files", dms_files_collection()),
        ("Workflows", workflows_collection()),
        ("Approvals", approvals_collection()),
        ("Access rules", rbac_collection()),
        ("Usage logs", usage_logs_collection()),
    )
    mongo_docs = 0
    mongo_bytes = 0
    for _label, collection in mongo_collections:
        count, size = _estimated_collection_bytes(collection)
        mongo_docs += count
        mongo_bytes += size
    mongo_cost = (mongo_bytes / (1024**3)) * RATE_MONGO_PER_GB_MONTH

    company_count = len(per_company) or 1
    for bucket in per_company.values():
        file_share = (bucket["bytes"] / blob_bytes) if blob_bytes else 0
        chunk_share = (bucket["chunks"] / indexed_chunks) if indexed_chunks else 0
        mongo_share = file_share if blob_bytes else (1 / company_count)
        bucket["cost"] += blob_cost * file_share + chunk_cost * chunk_share + mongo_cost * mongo_share

    active = sum(1 for item in companies if item.get("is_active"))
    users = sum(int(item.get("user_count") or 0) for item in companies)
    resource_events = usage["ai_calls"] + usage["ocr_calls"] + usage["search_queries"]
    total_cost = usage["ai_cost"] + usage["ocr_cost"] + vector_cost + blob_cost + mongo_cost

    company_rows = []
    for item in companies:
        bucket = per_company.get(str(item["id"]), {})
        company_rows.append(
            {
                "id": item["id"],
                "name": item["name"],
                "status": item.get("status") or "active",
                "is_active": bool(item.get("is_active")),
                "user_count": int(item.get("user_count") or 0),
                "file_count": int(bucket.get("files") or 0),
                "storage_bytes": int(bucket.get("bytes") or 0),
                "resource_events": int(bucket.get("events") or 0),
                "estimated_cost_usd": round(float(bucket.get("cost") or 0.0), 4),
            }
        )
    company_rows.sort(key=lambda row: (-row["estimated_cost_usd"], row["name"].lower()))

    return {
        "companies": {
            "total": len(companies),
            "active": active,
            "stopped": len(companies) - active,
            "users": users,
        },
        "documents": {
            "projects": dms_projects_collection().count_documents({}),
            "folders": dms_folders_collection().count_documents({}),
            "files": total_files,
            "versions": total_versions,
        },
        "resources": {
            "events": resource_events,
            "ai": {
                "calls": usage["ai_calls"],
                "tokens": usage["ai_tokens"],
                "cost_usd": round(usage["ai_cost"], 4),
            },
            "ocr": {
                "calls": usage["ocr_calls"],
                "pages": usage["ocr_pages"],
                "cost_usd": round(usage["ocr_cost"], 4),
            },
            "blob_storage": {
                "files": total_files,
                "size_bytes": blob_bytes,
                "cost_usd": round(blob_cost, 4),
            },
            "mongodb": {
                "documents": mongo_docs,
                "size_bytes": mongo_bytes,
                "cost_usd": round(mongo_cost, 4),
            },
            "vector_search": {
                "indexed_files": indexed_files,
                "indexed_chunks": indexed_chunks,
                "queries": usage["search_queries"],
                "cost_usd": round(vector_cost, 4),
            },
        },
        "cost": {
            "total_estimated_usd": round(total_cost, 4),
        },
        "company_rows": company_rows,
    }


def get_company_usage(
    company_id: str,
    start: datetime | None = None,
    end: datetime | None = None,
) -> dict[str, Any]:
    company_doc = None
    try:
        company_doc = companies_collection().find_one({"_id": ObjectId(company_id)})
    except Exception:  # noqa: BLE001
        company_doc = None

    scope = {"company_id": company_id}
    ranged = {**scope, **_range_query(start, end)}

    folder_names: dict[str, str] = {}
    for f in dms_folders_collection().find(scope, {"name": 1}):
        folder_names[str(f["_id"])] = str(f.get("name") or "Folder")

    def folder_label(folder_id: Any) -> str:
        return folder_names.get(str(folder_id or ""), "Root")

    # 1. Logged AI / OCR / Search events within the range
    buckets: dict[str, dict[str, Any]] = {
        "ai_extraction": {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost_usd": 0.0},
        "ai_chat": {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost_usd": 0.0},
        "embedding": {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost_usd": 0.0},
        "ocr": {"calls": 0, "pages": 0, "cost_usd": 0.0},
        "search": {"queries": 0, "cost_usd": 0.0},
    }
    tokens_by_folder: dict[str, float] = {}
    ocr_by_folder: dict[str, float] = {}

    logs = list(usage_logs_collection().find(ranged))
    for log in logs:
        log["created_at"] = _as_utc(log.get("created_at"))
    logs.sort(key=lambda item: item["created_at"] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)

    for log in logs:
        cat = str(log.get("category") or "")
        cost = float(log.get("estimated_cost_usd") or 0.0)
        folder = folder_label(log.get("folder_id"))
        if cat in ("ai_extraction", "ai_chat", "embedding"):
            b = buckets[cat]
            b["calls"] += 1
            b["prompt_tokens"] += int(log.get("prompt_tokens") or 0)
            b["completion_tokens"] += int(log.get("completion_tokens") or 0)
            b["total_tokens"] += int(log.get("total_tokens") or 0)
            b["cost_usd"] += cost
            tokens_by_folder[folder] = tokens_by_folder.get(folder, 0) + int(log.get("total_tokens") or 0)
        elif cat == "ocr":
            pages = int(log.get("pages") or 1)
            buckets["ocr"]["calls"] += 1
            buckets["ocr"]["pages"] += pages
            buckets["ocr"]["cost_usd"] += cost
            ocr_by_folder[folder] = ocr_by_folder.get(folder, 0) + pages
        elif cat == "search":
            queries = int(log.get("queries") or 1)
            buckets["search"]["queries"] += queries
            buckets["search"]["cost_usd"] += cost

    # 2. Blob storage & vector chunks from files uploaded within the range
    file_docs = list(dms_files_collection().find(ranged))
    total_files = len(file_docs)
    total_versions = 0
    blob_bytes = 0
    indexed_chunks = 0
    indexed_files = 0
    blob_by_type: dict[str, float] = {}
    blob_by_folder: dict[str, float] = {}
    chunks_by_folder: dict[str, float] = {}
    uploads: list[tuple[datetime, int, int]] = []
    for f in file_docs:
        size = 0
        versions = f.get("versions")
        if isinstance(versions, list) and versions:
            total_versions += len(versions)
            size = sum(int(v.get("size_bytes") or 0) for v in versions)
        else:
            total_versions += 1
            size = int(f.get("size_bytes") or 0)
        blob_bytes += size
        name = str(f.get("name") or "")
        ext = name.rsplit(".", 1)[-1].upper() if "." in name else "OTHER"
        blob_by_type[ext] = blob_by_type.get(ext, 0) + size
        folder = folder_label(f.get("folder_id"))
        blob_by_folder[folder] = blob_by_folder.get(folder, 0) + size
        chunks = 0
        extraction = f.get("ai_extraction") or {}
        if extraction.get("status") == "completed":
            indexed_files += 1
            chunks = int(extraction.get("chunk_count") or 0)
            indexed_chunks += chunks
            chunks_by_folder[folder] = chunks_by_folder.get(folder, 0) + chunks
        created = _as_utc(f.get("created_at"))
        if created:
            uploads.append((created, size, chunks))

    blob_cost = (blob_bytes / (1024**3)) * RATE_BLOB_PER_GB_MONTH

    # 3. MongoDB / Cosmos DB footprint (current snapshot)
    mongo_collections = [
        ("Users", users_collection()),
        ("Projects", dms_projects_collection()),
        ("Folders", dms_folders_collection()),
        ("Files", dms_files_collection()),
        ("Workflows", workflows_collection()),
        ("Approvals", approvals_collection()),
        ("Access rules", rbac_collection()),
        ("Usage logs", usage_logs_collection()),
    ]
    mongo_docs = 0
    mongo_bytes = 0
    mongo_by_collection: dict[str, float] = {}
    for label, col in mongo_collections:
        c, b = _collection_bytes(col, scope)
        mongo_docs += c
        mongo_bytes += b
        mongo_by_collection[label] = b
    mongo_cost = (mongo_bytes / (1024**3)) * RATE_MONGO_PER_GB_MONTH

    # 4. Vector DB / Azure AI Search
    chunk_cost = indexed_chunks * RATE_SEARCH_PER_CHUNK_MONTH
    vector_cost = buckets["search"]["cost_usd"] + chunk_cost

    total_ai_tokens = sum(buckets[k]["total_tokens"] for k in ("ai_extraction", "ai_chat", "embedding"))
    total_ai_cost = sum(buckets[k]["cost_usd"] for k in ("ai_extraction", "ai_chat", "embedding"))
    total_cost = total_ai_cost + buckets["ocr"]["cost_usd"] + vector_cost + blob_cost + mongo_cost

    # 5. Time series
    now = _now()
    series_end = end or now
    candidates = [log["created_at"] for log in logs if log["created_at"]] + [u[0] for u in uploads]
    series_start = start or (min(candidates) if candidates else series_end - timedelta(days=29))
    if series_end - series_start < timedelta(days=1):
        series_start = series_end - timedelta(days=1)
    monthly = (series_end - series_start) > timedelta(days=92)
    keys = _bucket_keys(series_start, series_end, monthly)
    series: dict[str, dict[str, Any]] = {
        k: {"date": k, "ai_cost": 0.0, "ocr_cost": 0.0, "search_cost": 0.0, "extraction_tokens": 0, "chat_tokens": 0, "embedding_tokens": 0, "uploads": 0}
        for k in keys
    }
    for log in logs:
        if not log["created_at"]:
            continue
        row = series.get(_bucket_key(log["created_at"], monthly))
        if row is None:
            continue
        cat = str(log.get("category") or "")
        cost = float(log.get("estimated_cost_usd") or 0.0)
        tokens = int(log.get("total_tokens") or 0)
        if cat == "ai_extraction":
            row["ai_cost"] += cost
            row["extraction_tokens"] += tokens
        elif cat == "ai_chat":
            row["ai_cost"] += cost
            row["chat_tokens"] += tokens
        elif cat == "embedding":
            row["ai_cost"] += cost
            row["embedding_tokens"] += tokens
        elif cat == "ocr":
            row["ocr_cost"] += cost
        elif cat == "search":
            row["search_cost"] += cost
    for created, _size, _chunks in uploads:
        row = series.get(_bucket_key(created, monthly))
        if row is not None:
            row["uploads"] += 1
    timeline = []
    for k in keys:
        row = series[k]
        for field in ("ai_cost", "ocr_cost", "search_cost"):
            row[field] = round(row[field], 6)
        timeline.append(row)

    recent = [
        {
            "id": str(log["_id"]),
            "category": str(log.get("category") or ""),
            "total_tokens": int(log.get("total_tokens") or 0),
            "pages": int(log.get("pages") or 0),
            "queries": int(log.get("queries") or 0),
            "detail": str(log.get("detail") or ""),
            "estimated_cost_usd": round(float(log.get("estimated_cost_usd") or 0.0), 6),
            "created_at": _iso(log.get("created_at")),
        }
        for log in logs[:10]
    ]

    def bucket_out(key: str) -> dict[str, Any]:
        return {**buckets[key], "cost_usd": round(buckets[key]["cost_usd"], 4)}

    return {
        "company_id": company_id,
        "company_name": str((company_doc or {}).get("name") or ""),
        "range": {
            "start": _iso(start),
            "end": _iso(end),
            "granularity": "month" if monthly else "day",
        },
        "summary": {
            "total_estimated_cost_usd": round(total_cost, 4),
            "total_ai_tokens": total_ai_tokens,
            "total_ai_cost_usd": round(total_ai_cost, 4),
            "blob_bytes": blob_bytes,
            "mongo_bytes": mongo_bytes,
            "indexed_chunks": indexed_chunks,
            "ocr_pages": buckets["ocr"]["pages"],
        },
        "ai_tokens": {
            "extraction": bucket_out("ai_extraction"),
            "chatbot": bucket_out("ai_chat"),
            "embeddings": bucket_out("embedding"),
        },
        "resources": {
            "ai": {
                "total_tokens": total_ai_tokens,
                "cost_usd": round(total_ai_cost, 4),
                "breakdown": [
                    {"name": "Extraction", "value": buckets["ai_extraction"]["total_tokens"]},
                    {"name": "Chatbot", "value": buckets["ai_chat"]["total_tokens"]},
                    {"name": "Embeddings", "value": buckets["embedding"]["total_tokens"]},
                ],
                "secondary": _top(tokens_by_folder),
            },
            "mongodb": {
                "documents": mongo_docs,
                "size_bytes": mongo_bytes,
                "cost_usd": round(mongo_cost, 4),
                "breakdown": _top(mongo_by_collection),
            },
            "blob_storage": {
                "files": total_files,
                "versions": total_versions,
                "size_bytes": blob_bytes,
                "cost_usd": round(blob_cost, 4),
                "breakdown": _top(blob_by_type),
                "secondary": _top(blob_by_folder),
            },
            "vector_search": {
                "indexed_files": indexed_files,
                "indexed_chunks": indexed_chunks,
                "queries": buckets["search"]["queries"],
                "cost_usd": round(vector_cost, 4),
                "breakdown": [
                    {"name": "Index storage", "value": round(chunk_cost, 6)},
                    {"name": "Search queries", "value": round(buckets["search"]["cost_usd"], 6)},
                ],
                "secondary": _top(chunks_by_folder),
            },
            "ocr": {
                "calls": buckets["ocr"]["calls"],
                "pages": buckets["ocr"]["pages"],
                "cost_usd": round(buckets["ocr"]["cost_usd"], 4),
                "breakdown": _top(ocr_by_folder),
            },
        },
        "timeline": timeline,
        "recent_activity": recent,
    }
