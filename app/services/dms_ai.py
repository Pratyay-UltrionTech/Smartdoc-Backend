"""Folder-level AI extraction for DMS files.

Pipeline: OCR (Azure Document Intelligence) -> chunk -> embed (Azure OpenAI)
-> index (Azure AI Search) -> per-field vector retrieval -> GPT extraction
driven by one global prompt filled with the folder's description and fields.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bson import ObjectId
from openai import AzureOpenAI

from app.config import get_settings
from app.services.chunking import chunk_text
from app.services.embeddings import EmbeddingService
from app.services.mongo import dms_files_collection, dms_folders_collection
from app.services.ocr import OcrService
from app.services.search import SearchService
from app.services.usage import record_usage

logger = logging.getLogger(__name__)

MAX_FIELDS = 40
MAX_CONTEXT_CHUNKS = 24
LOCAL_TEXT_EXTENSIONS = {".txt", ".csv", ".md", ".json"}
OCR_EXTENSIONS = {
    ".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".heif",
    ".docx", ".xlsx", ".pptx", ".html",
}

GLOBAL_EXTRACTION_PROMPT = """You are a precise document data extraction engine.

Document type: {description}

Extract the following fields from the document excerpts:
{field_lines}

Rules:
- Use only information supported by the excerpts. Never invent values.
- If a field is not present, return an empty string for its value and 0 confidence.
- Keep values clean and concise; preserve numbers, currency, and identifiers exactly.
- Prefer dd-mm-yyyy for dates when the date is unambiguous.
- "evidence" is a short phrase copied verbatim from the excerpts that contains the value.
- "confidence" is a number from 0 to 100.

Return JSON only, with exactly these keys:
{schema}"""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def vector_metadata(file_id: str) -> str:
    return f"dms:{file_id}"


def normalize_fields(raw: list[Any]) -> list[dict[str, str]]:
    seen: set[str] = set()
    fields: list[dict[str, str]] = []
    for item in raw or []:
        if isinstance(item, dict):
            name = str(item.get("name") or "").strip()
            hint = str(item.get("hint") or "").strip()
        else:
            name, hint = str(item or "").strip(), ""
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        fields.append({"name": name[:80], "hint": hint[:200]})
    return fields[:MAX_FIELDS]


def _set_status(file_oid: ObjectId, version: str, status: str, **extra: Any) -> None:
    query: dict[str, Any] = {"_id": file_oid}
    if version == "1.0":
        query["$or"] = [{"version": version}, {"version": {"$exists": False}}]
    else:
        query["version"] = version
    dms_files_collection().update_one(
        query,
        {"$set": {"ai_extraction": {"status": status, "version": version, "updated_at": _now(), **extra}}},
    )


def mark_pending(file_id: str) -> None:
    doc = dms_files_collection().find_one({"_id": ObjectId(file_id)}, {"version": 1})
    if doc:
        _set_status(doc["_id"], str(doc.get("version") or "1.0"), "pending")


def _read_text(path: Path, filename: str) -> str:
    ext = (Path(filename).suffix or path.suffix).lower()
    data = path.read_bytes()
    if ext in LOCAL_TEXT_EXTENSIONS:
        return data.decode("utf-8", errors="ignore").strip()
    if ext not in OCR_EXTENSIONS:
        raise ValueError(f"AI extraction does not support {ext or 'this'} files.")
    return str(OcrService(get_settings()).analyze(data).get("text") or "").strip()


def _build_context(
    chunks: list[dict[str, Any]],
    fields: list[dict[str, str]],
    embeddings: EmbeddingService,
    search: SearchService,
    metadata: str,
) -> list[str]:
    all_text = [str(c["content"]) for c in chunks]
    if len(all_text) <= 8:
        return all_text

    queries = [f"{f['name']}: {f['hint']}" if f["hint"] else f["name"] for f in fields]
    query_vectors = embeddings.embed_texts(queries)
    retrieved: list[str] = []
    for vector in query_vectors:
        retrieved.extend(
            search.vector_search(query_vector=vector, document_id=metadata, top_k=4)
        )
    return list(dict.fromkeys(all_text[:2] + retrieved))[:MAX_CONTEXT_CHUNKS]


def _call_llm(
    description: str,
    fields: list[dict[str, str]],
    context: list[str],
    *,
    company_id: str | None = None,
    project_id: str = "",
    folder_id: str = "",
    file_id: str = "",
    file_name: str = "",
) -> dict[str, Any]:
    settings = get_settings()
    client = AzureOpenAI(
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_api_version,
        azure_endpoint=settings.azure_openai_endpoint,
    )
    field_lines = "\n".join(
        f"- {f['name']}" + (f": {f['hint']}" if f["hint"] else "") for f in fields
    )
    schema = json.dumps(
        {f["name"]: {"value": "", "evidence": "", "confidence": 0} for f in fields}, indent=2
    )
    system_prompt = GLOBAL_EXTRACTION_PROMPT.format(
        description=description or "General business document",
        field_lines=field_lines,
        schema=schema,
    )
    excerpts = "\n\n---\n\n".join(context)
    response = client.chat.completions.create(
        model=settings.azure_gpt_deployment,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Document excerpts:\n{excerpts}"},
        ],
    )
    usage = getattr(response, "usage", None)
    if usage:
        record_usage(
            company_id=company_id,
            category="ai_extraction",
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            total_tokens=int(getattr(usage, "total_tokens", 0) or 0),
            project_id=project_id,
            folder_id=folder_id,
            file_id=file_id,
            detail=f"Extracted {file_name}",
        )
    try:
        return json.loads(response.choices[0].message.content or "{}")
    except json.JSONDecodeError:
        return {}


def _parse_result(parsed: dict[str, Any], fields: list[dict[str, str]]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for field in fields:
        item = parsed.get(field["name"], "")
        if isinstance(item, dict):
            value = str(item.get("value") or "").strip()
            evidence = str(item.get("evidence") or "").strip()
            try:
                confidence = float(item.get("confidence") or 0)
            except (TypeError, ValueError):
                confidence = 0.0
        else:
            value, evidence = str(item or "").strip(), ""
            confidence = 80.0 if value else 0.0
        if confidence <= 1 and value:
            confidence *= 100
        results.append(
            {
                "name": field["name"],
                "value": value,
                "evidence": evidence,
                "confidence": round(max(0.0, min(100.0, confidence)), 1) if value else 0.0,
            }
        )
    return results


def run_file_extraction(file_id: str) -> None:
    """Run the full AI pipeline for the current version of a file. Safe to run in background."""
    file_oid = ObjectId(file_id)
    doc = dms_files_collection().find_one({"_id": file_oid})
    if not doc:
        return
    version = str(doc.get("version") or "1.0")
    folder = dms_folders_collection().find_one({"_id": ObjectId(str(doc.get("folder_id")))})
    config = (folder or {}).get("ai_config") or {}
    fields = normalize_fields(config.get("fields") or [])
    if not fields:
        return

    _set_status(file_oid, version, "processing")
    settings = get_settings()
    metadata = vector_metadata(file_id)
    company_id = str(doc.get("company_id") or "") or None
    project_id = str(doc.get("project_id") or "")
    folder_id = str(doc.get("folder_id") or "")
    file_name = str(doc.get("name") or "")
    try:
        text = _read_text(Path(str(doc.get("storage_path") or "")), file_name)
        if not text:
            raise ValueError("No readable text was found in this file.")
        ext = Path(file_name).suffix.lower()
        if ext in OCR_EXTENSIONS:
            est_pages = max(1, (len(text) // 2500) + 1)
            record_usage(
                company_id=company_id,
                category="ocr",
                pages=est_pages,
                project_id=project_id,
                folder_id=folder_id,
                file_id=file_id,
                detail=f"OCR {file_name}",
            )

        chunks = chunk_text(text, settings)
        if not chunks:
            raise ValueError("The document produced no text chunks.")

        embeddings = EmbeddingService(settings)
        search = SearchService(settings)
        chunk_texts = [str(c["content"]) for c in chunks]
        vectors = embeddings.embed_texts(chunk_texts)
        est_embed_tokens = max(1, sum(len(t) for t in chunk_texts) // 4)
        record_usage(
            company_id=company_id,
            category="embedding",
            total_tokens=est_embed_tokens,
            project_id=project_id,
            folder_id=folder_id,
            file_id=file_id,
            detail=f"Embedded {len(chunks)} chunks for {file_name}",
        )
        search.ensure_index(len(vectors[0]))
        search.delete_by_metadata(metadata)
        search.upsert_chunks(
            [
                {
                    "id": f"dms_{file_id}_{int(chunk['chunk_id'])}",
                    "content": chunk["content"],
                    "embedding": vector,
                    "metadata": metadata,
                }
                for chunk, vector in zip(chunks, vectors, strict=True)
            ]
        )

        context = _build_context(chunks, fields, embeddings, search, metadata)
        parsed = _call_llm(
            str(config.get("description") or ""),
            fields,
            context,
            company_id=company_id,
            project_id=project_id,
            folder_id=folder_id,
            file_id=file_id,
            file_name=file_name,
        )
        results = _parse_result(parsed, fields)
        _set_status(
            file_oid,
            version,
            "completed",
            fields=results,
            chunk_count=len(chunks),
            config_description=str(config.get("description") or ""),
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("DMS AI extraction failed for file %s", file_id)
        _set_status(file_oid, version, "failed", error=str(exc)[:500])


def delete_file_vectors(file_id: str) -> None:
    try:
        SearchService(get_settings()).delete_by_metadata(vector_metadata(file_id))
    except Exception:  # noqa: BLE001
        logger.warning("Could not delete vectors for DMS file %s", file_id)
