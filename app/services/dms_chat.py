"""Folder-scoped document Q&A for AI-enabled DMS folders.

Retrieval reuses the chunks indexed by the extraction pipeline (Azure AI Search),
restricted to files that live directly in the requested folder.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import HTTPException
from openai import AzureOpenAI

from app.config import get_settings
from app.services.auth import CurrentUser
from app.services.dms import _folder_has_ai, _get_project_or_404, _parse_oid, _scope_filter
from app.services.dms_ai import vector_metadata
from app.services.embeddings import EmbeddingService
from app.services.mongo import dms_files_collection, dms_folders_collection
from app.services.search import SearchService
from app.services.usage import record_usage

logger = logging.getLogger(__name__)

MAX_HISTORY_MESSAGES = 8
MAX_CONTEXT_CHUNKS = 8

CHAT_SYSTEM_PROMPT = """You are SmartDoc Assistant, answering questions about the documents in the folder "{folder_name}".
Folder description: {description}

Rules:
- Answer only from the document excerpts provided. Never use outside knowledge or guess.
- If the excerpts do not contain the answer, say you couldn't find it in this folder's documents.
- When you state a fact, mention which document it came from using its file name in square brackets, e.g. [policy.pdf].
- Be concise and clear. Use short paragraphs or bullet lists when helpful.
- Preserve numbers, amounts, dates, and identifiers exactly as written."""


def _clean_history(history: list[dict[str, Any]]) -> list[dict[str, str]]:
    cleaned: list[dict[str, str]] = []
    for item in history[-MAX_HISTORY_MESSAGES:]:
        role = str(item.get("role") or "")
        content = str(item.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            cleaned.append({"role": role, "content": content[:4000]})
    return cleaned


def _retrieval_query(question: str, history: list[dict[str, str]]) -> str:
    previous_user = [m["content"] for m in history if m["role"] == "user"][-2:]
    return "\n".join([*previous_user, question])[-2000:]


def answer_folder_question(
    project_id: str,
    folder_id: str,
    *,
    question: str,
    history: list[dict[str, Any]],
    user: CurrentUser,
) -> dict[str, Any]:
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise HTTPException(status_code=400, detail="Please type a question.")

    _get_project_or_404(project_id, user)
    foid = _parse_oid(folder_id, "folder id")
    folder = dms_folders_collection().find_one(
        {"_id": foid, "project_id": project_id, **_scope_filter(user)}
    )
    if not folder:
        raise HTTPException(status_code=404, detail="Folder not found.")
    if not _folder_has_ai(folder):
        raise HTTPException(status_code=400, detail="AI is not enabled for this folder.")

    files = list(
        dms_files_collection().find(
            {"folder_id": folder_id, "project_id": project_id, **_scope_filter(user)},
            {"name": 1, "ai_extraction": 1},
        )
    )
    indexed = [f for f in files if (f.get("ai_extraction") or {}).get("status") == "completed"]
    if not indexed:
        processing = any(
            (f.get("ai_extraction") or {}).get("status") in ("pending", "processing") for f in files
        )
        return {
            "answer": (
                "The documents in this folder are still being processed. Please try again in a moment."
                if processing
                else "There are no processed documents in this folder yet. Upload a file to start asking questions."
            ),
            "sources": [],
        }

    names_by_meta = {vector_metadata(str(f["_id"])): (str(f["_id"]), str(f.get("name") or "")) for f in indexed}
    clean_history = _clean_history(history)

    settings = get_settings()
    try:
        embeddings = EmbeddingService(settings)
        search = SearchService(settings)
        retrieval_query = _retrieval_query(cleaned_question, clean_history)
        query_vector = embeddings.embed_texts([retrieval_query])[0]
        hits = search.vector_search_in(
            query_vector=query_vector,
            query_text=cleaned_question,
            metadata_values=list(names_by_meta.keys()),
            top_k=MAX_CONTEXT_CHUNKS,
        )
        record_usage(
            company_id=user.company_id,
            category="search",
            queries=1,
            project_id=project_id,
            folder_id=folder_id,
            detail=f"Chat search in {folder.get('name') or 'folder'}",
        )
        record_usage(
            company_id=user.company_id,
            category="embedding",
            total_tokens=max(1, len(retrieval_query) // 4),
            project_id=project_id,
            folder_id=folder_id,
            detail=f"Chat query embedding",
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Folder chat retrieval failed for folder %s", folder_id)
        raise HTTPException(status_code=502, detail="Unable to search this folder's documents right now.") from exc

    hits = [h for h in hits if h["metadata"] in names_by_meta]
    if not hits:
        return {
            "answer": "I couldn't find anything related to that in this folder's documents.",
            "sources": [],
        }

    excerpts: list[str] = []
    sources: dict[str, dict[str, str]] = {}
    for hit in hits:
        file_id, file_name = names_by_meta[hit["metadata"]]
        excerpts.append(f"[{file_name}]\n{hit['content']}")
        sources.setdefault(file_id, {"file_id": file_id, "file_name": file_name})

    config = folder.get("ai_config") or {}
    system_prompt = CHAT_SYSTEM_PROMPT.format(
        folder_name=str(folder.get("name") or "this folder"),
        description=str(config.get("description") or "General business documents"),
    )
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    messages.extend(clean_history)
    messages.append(
        {
            "role": "user",
            "content": "Document excerpts:\n\n"
            + "\n\n---\n\n".join(excerpts)
            + f"\n\nQuestion: {cleaned_question}",
        }
    )

    try:
        client = AzureOpenAI(
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_api_version,
            azure_endpoint=settings.azure_openai_endpoint,
        )
        response = client.chat.completions.create(
            model=settings.azure_gpt_deployment,
            temperature=0.1,
            messages=messages,
        )
        usage = getattr(response, "usage", None)
        if usage:
            record_usage(
                company_id=user.company_id,
                category="ai_chat",
                prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                total_tokens=int(getattr(usage, "total_tokens", 0) or 0),
                project_id=project_id,
                folder_id=folder_id,
                detail=f"Chatbot in {folder.get('name') or 'folder'}",
            )
        answer = (response.choices[0].message.content or "").strip()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Folder chat completion failed for folder %s", folder_id)
        raise HTTPException(status_code=502, detail="The AI assistant is unavailable right now.") from exc

    cited = [s for s in sources.values() if f"[{s['file_name']}]" in answer]
    return {
        "answer": answer or "I couldn't generate an answer. Please try rephrasing your question.",
        "sources": cited,
    }
