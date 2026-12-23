"""Document Management System (DMS) service: projects, folders, and multi-file uploads."""

from __future__ import annotations

import csv
import html
import re
import uuid
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bson import ObjectId
from fastapi import HTTPException, UploadFile

from app.services.auth import CurrentUser
from app.services.mongo import (
    approvals_collection,
    dms_files_collection,
    dms_folders_collection,
    dms_projects_collection,
    workflows_collection,
)
from app.services.dms_ai import mark_pending, normalize_fields
from app.services.rbac import (
    CLIENT_ADMIN,
    project_access,
    remove_project,
    require_ai_config_access,
    require_project_access,
)

UPLOAD_ROOT = Path(__file__).resolve().parents[2] / "uploads" / "dms"
MAX_FILE_BYTES = 50 * 1024 * 1024  # 50 MB per file


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_oid(value: str, label: str = "id") -> ObjectId:
    try:
        return ObjectId(value)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid {label}.") from exc


def _scope_filter(user: CurrentUser) -> dict[str, Any]:
    """Scope DMS records to the user's company (or user id if no company)."""
    if user.company_id:
        return {"company_id": user.company_id}
    return {"owner_id": user.id}


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (name or "file").strip())
    return cleaned[:120] or "file"


def _require_project_manager(user: CurrentUser) -> None:
    if user.is_admin or not user.company_id or user.user_type == CLIENT_ADMIN:
        return
    raise HTTPException(status_code=403, detail="Only Client Admins can manage projects.")


def serialize_project(
    doc: dict[str, Any],
    *,
    folder_count: int = 0,
    file_count: int = 0,
    access: dict[str, bool] | None = None,
) -> dict[str, Any]:
    return {
        "id": str(doc["_id"]),
        "name": str(doc.get("name") or ""),
        "description": str(doc.get("description") or ""),
        "folder_count": folder_count,
        "file_count": file_count,
        "access": access or {"read": True, "write": True},
        "created_by_name": str(doc.get("created_by_name") or ""),
        "created_at": (
            doc["created_at"].isoformat()
            if isinstance(doc.get("created_at"), datetime)
            else doc.get("created_at")
        ),
    }


def _serialize_ai_config(config: Any) -> dict[str, Any] | None:
    if not isinstance(config, dict) or not config.get("fields"):
        return None
    return {
        "description": str(config.get("description") or ""),
        "fields": normalize_fields(config.get("fields") or []),
        "updated_by_name": str(config.get("updated_by_name") or ""),
        "updated_at": _iso(config.get("updated_at")),
    }


def _serialize_ai_extraction(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict) or not value.get("status"):
        return None
    return {
        "status": str(value.get("status")),
        "version": str(value.get("version") or ""),
        "fields": value.get("fields") or [],
        "error": str(value.get("error") or ""),
        "updated_at": _iso(value.get("updated_at")),
        "saved": bool(value.get("saved", False)),
        "saved_at": _iso(value.get("saved_at")),
        "saved_by_name": str(value.get("saved_by_name") or ""),
        "approval_status": str(value.get("approval_status") or ""),
        "rejection_reason": str(value.get("rejection_reason") or ""),
    }


def serialize_folder(doc: dict[str, Any], *, file_count: int = 0) -> dict[str, Any]:
    return {
        "id": str(doc["_id"]),
        "project_id": str(doc.get("project_id") or ""),
        "parent_id": doc.get("parent_id"),
        "is_root": bool(doc.get("is_root", False)),
        "name": str(doc.get("name") or ""),
        "file_count": file_count,
        "ai_config": _serialize_ai_config(doc.get("ai_config")),
        "created_at": (
            doc["created_at"].isoformat()
            if isinstance(doc.get("created_at"), datetime)
            else doc.get("created_at")
        ),
    }


def _iso(value: Any) -> Any:
    return value.isoformat() if isinstance(value, datetime) else value


def serialize_file(
    doc: dict[str, Any],
    *,
    folder_name: str = "",
    has_workflow: bool = False,
) -> dict[str, Any]:
    raw_versions = doc.get("versions")
    if isinstance(raw_versions, list) and raw_versions:
        versions = [
            {
                "version": str(v.get("version") or "1.0"),
                "name": str(v.get("name") or doc.get("name") or ""),
                "content_type": str(v.get("content_type") or "application/octet-stream"),
                "size_bytes": int(v.get("size_bytes") or 0),
                "uploaded_by_name": str(v.get("uploaded_by_name") or ""),
                "created_at": _iso(v.get("created_at")),
            }
            for v in reversed(raw_versions)
        ]
    else:
        versions = [
            {
                "version": str(doc.get("version") or "1.0"),
                "name": str(doc.get("name") or ""),
                "content_type": str(doc.get("content_type") or "application/octet-stream"),
                "size_bytes": int(doc.get("size_bytes") or 0),
                "uploaded_by_name": str(doc.get("uploaded_by_name") or ""),
                "created_at": _iso(doc.get("created_at")),
            }
        ]

    current_version = str(doc.get("version") or versions[0]["version"] or "1.0")
    return {
        "id": str(doc["_id"]),
        "project_id": str(doc.get("project_id") or ""),
        "folder_id": str(doc.get("folder_id") or ""),
        "folder_name": folder_name or str(doc.get("folder_name") or ""),
        "name": str(doc.get("name") or ""),
        "version": current_version,
        "versions": versions,
        "ai_extraction": _serialize_ai_extraction(doc.get("ai_extraction")),
        "has_workflow": has_workflow,
        "upload_status": str(doc.get("upload_status") or ""),
        "content_type": str(doc.get("content_type") or "application/octet-stream"),
        "size_bytes": int(doc.get("size_bytes") or 0),
        "uploaded_by_name": str(doc.get("uploaded_by_name") or ""),
        "created_at": _iso(doc.get("created_at")),
    }


def list_projects(user: CurrentUser) -> list[dict[str, Any]]:
    scope = _scope_filter(user)
    access_by_id: dict[str, dict[str, bool]] = {}
    projects = []
    for project in dms_projects_collection().find(scope):
        access = project_access(user, str(project["_id"]))
        if access["read"]:
            access_by_id[str(project["_id"])] = access
            projects.append(project)
    projects.sort(
        key=lambda item: item.get("created_at") or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )

    folder_counts: dict[str, int] = {}
    for folder in dms_folders_collection().find(scope, {"project_id": 1}):
        pid = str(folder.get("project_id") or "")
        if pid:
            folder_counts[pid] = folder_counts.get(pid, 0) + 1

    file_counts: dict[str, int] = {}
    for file_doc in dms_files_collection().find(scope, {"project_id": 1}):
        pid = str(file_doc.get("project_id") or "")
        if pid:
            file_counts[pid] = file_counts.get(pid, 0) + 1

    return [
        serialize_project(
            p,
            folder_count=folder_counts.get(str(p["_id"]), 0),
            file_count=file_counts.get(str(p["_id"]), 0),
            access=access_by_id.get(str(p["_id"])),
        )
        for p in projects
    ]


def create_project(*, name: str, description: str, user: CurrentUser) -> dict[str, Any]:
    _require_project_manager(user)
    cleaned_name = (name or "").strip()
    if not cleaned_name:
        raise HTTPException(status_code=400, detail="Project name is required.")

    scope = _scope_filter(user)
    collection = dms_projects_collection()
    if collection.find_one({**scope, "name_lower": cleaned_name.lower()}):
        raise HTTPException(status_code=409, detail="A project with this name already exists.")

    doc: dict[str, Any] = {
        **scope,
        "name": cleaned_name,
        "name_lower": cleaned_name.lower(),
        "description": (description or "").strip(),
        "created_by": user.id,
        "created_by_name": user.name or user.email,
        "created_at": _now(),
    }
    result = collection.insert_one(doc)
    doc["_id"] = result.inserted_id
    _ensure_root_folder(doc, user)
    return serialize_project(doc, folder_count=1, file_count=0)


def _ensure_root_folder(project: dict[str, Any], user: CurrentUser) -> dict[str, Any]:
    pid = str(project["_id"])
    scope = _scope_filter(user)
    folders = dms_folders_collection()
    root = folders.find_one({"project_id": pid, **scope, "is_root": True})
    if root:
        return root
    root_doc: dict[str, Any] = {
        **scope,
        "project_id": pid,
        "parent_id": None,
        "is_root": True,
        "name": str(project.get("name") or "Root"),
        "name_lower": str(project.get("name") or "root").lower(),
        "created_by": user.id,
        "created_at": project.get("created_at") or _now(),
    }
    res = folders.insert_one(root_doc)
    root_doc["_id"] = res.inserted_id
    return root_doc


def _get_project_or_404(
    project_id: str, user: CurrentUser, *, write: bool = False
) -> dict[str, Any]:
    oid = _parse_oid(project_id, "project id")
    project = dms_projects_collection().find_one({"_id": oid, **_scope_filter(user)})
    if not project:
        raise HTTPException(status_code=404, detail="Project not found.")
    require_project_access(user, project_id, write=write)
    return project


def delete_project(project_id: str, user: CurrentUser) -> list[str]:
    _require_project_manager(user)
    project = _get_project_or_404(project_id, user, write=True)
    pid = str(project["_id"])
    scope = _scope_filter(user)

    removed_file_ids: list[str] = []
    for file_doc in dms_files_collection().find({"project_id": pid, **scope}):
        removed_file_ids.append(str(file_doc["_id"]))
        storage_path = file_doc.get("storage_path")
        if storage_path:
            try:
                Path(storage_path).unlink(missing_ok=True)
            except OSError:
                pass

    dms_files_collection().delete_many({"project_id": pid, **scope})
    dms_folders_collection().delete_many({"project_id": pid, **scope})
    dms_projects_collection().delete_one({"_id": project["_id"]})
    if user.company_id:
        remove_project(str(user.company_id), pid)
    return removed_file_ids


def list_folders(project_id: str, user: CurrentUser) -> list[dict[str, Any]]:
    project = _get_project_or_404(project_id, user)
    _ensure_root_folder(project, user)
    scope = _scope_filter(user)
    folders = list(dms_folders_collection().find({"project_id": project_id, **scope}))
    folders.sort(
        key=lambda item: (
            0 if item.get("is_root") else 1,
            item.get("created_at") or datetime.min.replace(tzinfo=timezone.utc),
        )
    )

    file_counts: dict[str, int] = {}
    for file_doc in dms_files_collection().find({"project_id": project_id, **scope}, {"folder_id": 1}):
        fid = str(file_doc.get("folder_id") or "")
        if fid:
            file_counts[fid] = file_counts.get(fid, 0) + 1

    return [serialize_folder(f, file_count=file_counts.get(str(f["_id"]), 0)) for f in folders]


def create_folder(
    project_id: str,
    *,
    name: str,
    parent_id: str | None = None,
    user: CurrentUser,
) -> dict[str, Any]:
    project = _get_project_or_404(project_id, user, write=True)
    root = _ensure_root_folder(project, user)
    cleaned_name = (name or "").strip()
    if not cleaned_name:
        raise HTTPException(status_code=400, detail="Folder name is required.")

    scope = _scope_filter(user)
    collection = dms_folders_collection()
    resolved_parent_id = (parent_id or "").strip() or str(root["_id"])
    parent_oid = _parse_oid(resolved_parent_id, "parent folder id")
    if not collection.find_one({"_id": parent_oid, "project_id": project_id, **scope}):
        raise HTTPException(status_code=404, detail="Parent folder not found.")

    if collection.find_one(
        {
            "project_id": project_id,
            "parent_id": resolved_parent_id,
            **scope,
            "name_lower": cleaned_name.lower(),
        }
    ):
        raise HTTPException(
            status_code=409,
            detail="A subfolder with this name already exists here.",
        )

    doc: dict[str, Any] = {
        **scope,
        "project_id": project_id,
        "parent_id": resolved_parent_id,
        "is_root": False,
        "name": cleaned_name,
        "name_lower": cleaned_name.lower(),
        "created_by": user.id,
        "created_at": _now(),
    }
    result = collection.insert_one(doc)
    doc["_id"] = result.inserted_id
    return serialize_folder(doc, file_count=0)


def delete_folder(project_id: str, folder_id: str, user: CurrentUser) -> list[str]:
    _get_project_or_404(project_id, user, write=True)
    foid = _parse_oid(folder_id, "folder id")
    scope = _scope_filter(user)
    folders_col = dms_folders_collection()
    folder = folders_col.find_one({"_id": foid, "project_id": project_id, **scope})
    if not folder:
        raise HTTPException(status_code=404, detail="Folder not found.")
    if folder.get("is_root"):
        raise HTTPException(status_code=400, detail="Cannot delete the root project folder.")

    # Collect target folder and all nested descendant folders
    all_folders = list(folders_col.find({"project_id": project_id, **scope}, {"_id": 1, "parent_id": 1}))
    children_map: dict[str, list[str]] = {}
    for item in all_folders:
        pid = str(item.get("parent_id") or "")
        children_map.setdefault(pid, []).append(str(item["_id"]))

    to_delete_ids: list[str] = []
    stack = [folder_id]
    while stack:
        current = stack.pop()
        to_delete_ids.append(current)
        stack.extend(children_map.get(current, []))

    removed_file_ids: list[str] = []
    for file_doc in dms_files_collection().find({"folder_id": {"$in": to_delete_ids}, **scope}):
        removed_file_ids.append(str(file_doc["_id"]))
        storage_path = file_doc.get("storage_path")
        if storage_path:
            try:
                Path(storage_path).unlink(missing_ok=True)
            except OSError:
                pass

    dms_files_collection().delete_many({"folder_id": {"$in": to_delete_ids}, **scope})
    folders_col.delete_many({"_id": {"$in": [ObjectId(fid) for fid in to_delete_ids]}})
    return removed_file_ids


def _folder_has_ai(folder: dict[str, Any] | None) -> bool:
    return bool(((folder or {}).get("ai_config") or {}).get("fields"))


def _pending_extraction(version: str) -> dict[str, Any]:
    return {"status": "pending", "version": version, "updated_at": _now()}


def set_folder_ai_config(
    project_id: str,
    folder_id: str,
    *,
    description: str,
    fields: list[Any],
    reprocess_existing: bool,
    user: CurrentUser,
) -> tuple[dict[str, Any], list[str]]:
    require_ai_config_access(user)
    _get_project_or_404(project_id, user, write=True)
    foid = _parse_oid(folder_id, "folder id")
    scope = _scope_filter(user)
    folder = dms_folders_collection().find_one({"_id": foid, "project_id": project_id, **scope})
    if not folder:
        raise HTTPException(status_code=404, detail="Folder not found.")

    cleaned_description = (description or "").strip()
    cleaned_fields = normalize_fields(fields)
    if not cleaned_description:
        raise HTTPException(status_code=400, detail="Please add a short description of the documents.")
    if not cleaned_fields:
        raise HTTPException(status_code=400, detail="Please add at least one field to extract.")

    config = {
        "description": cleaned_description[:1000],
        "fields": cleaned_fields,
        "updated_by": user.id,
        "updated_by_name": user.name or user.email,
        "updated_at": _now(),
    }
    dms_folders_collection().update_one({"_id": foid}, {"$set": {"ai_config": config}})

    queued: list[str] = []
    if reprocess_existing:
        for file_doc in dms_files_collection().find({"folder_id": folder_id, **scope}, {"version": 1}):
            dms_files_collection().update_one(
                {"_id": file_doc["_id"]},
                {"$set": {"ai_extraction": _pending_extraction(str(file_doc.get("version") or "1.0"))}},
            )
            queued.append(str(file_doc["_id"]))

    updated = dms_folders_collection().find_one({"_id": foid}) or folder
    return serialize_folder(updated), queued


def clear_folder_ai_config(project_id: str, folder_id: str, user: CurrentUser) -> dict[str, Any]:
    require_ai_config_access(user)
    _get_project_or_404(project_id, user, write=True)
    foid = _parse_oid(folder_id, "folder id")
    scope = _scope_filter(user)
    folder = dms_folders_collection().find_one({"_id": foid, "project_id": project_id, **scope})
    if not folder:
        raise HTTPException(status_code=404, detail="Folder not found.")
    dms_folders_collection().update_one({"_id": foid}, {"$unset": {"ai_config": ""}})
    updated = dms_folders_collection().find_one({"_id": foid}) or folder
    return serialize_folder(updated)


def queue_file_extraction(file_id: str, user: CurrentUser) -> dict[str, Any]:
    oid = _parse_oid(file_id, "file id")
    doc = dms_files_collection().find_one({"_id": oid, **_scope_filter(user)})
    if not doc:
        raise HTTPException(status_code=404, detail="File not found.")
    require_project_access(user, str(doc.get("project_id") or ""), write=True)
    extraction_state = doc.get("ai_extraction") or {}
    if extraction_state.get("saved"):
        raise HTTPException(status_code=400, detail="Extracted data is already saved and locked.")
    if extraction_state.get("approval_status") == "pending_approval":
        raise HTTPException(
            status_code=400,
            detail="Extracted data is currently pending approval and cannot be re-run.",
        )
    folder = dms_folders_collection().find_one({"_id": ObjectId(str(doc.get("folder_id")))})
    if not _folder_has_ai(folder):
        raise HTTPException(status_code=400, detail="AI is not set up for this folder.")
    mark_pending(file_id)
    return serialize_file(dms_files_collection().find_one({"_id": oid}) or doc)


def save_file_extraction(
    file_id: str,
    *,
    fields: list[dict[str, Any]],
    user: CurrentUser,
) -> dict[str, Any]:
    oid = _parse_oid(file_id, "file id")
    doc = dms_files_collection().find_one({"_id": oid, **_scope_filter(user)})
    if not doc:
        raise HTTPException(status_code=404, detail="File not found.")
    require_project_access(user, str(doc.get("project_id") or ""), write=True)
    extraction = doc.get("ai_extraction") or {}
    if not extraction.get("status"):
        raise HTTPException(status_code=400, detail="No extracted data found for this file.")

    existing_by_name = {
        str(f.get("name") or ""): f for f in (extraction.get("fields") or []) if isinstance(f, dict)
    }
    updated_fields: list[dict[str, Any]] = []
    for item in fields:
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        prev = existing_by_name.get(name, {})
        updated_fields.append(
            {
                "name": name,
                "value": str(item.get("value") or "").strip(),
                "evidence": str(prev.get("evidence") or ""),
                "confidence": prev.get("confidence", 0.0),
            }
        )

    now = _now()
    project_id = str(doc.get("project_id") or "")
    folder_id = str(doc.get("folder_id") or "")
    wf_query: dict[str, Any] = {
        "project_id": project_id,
        "folder_id": folder_id,
        "$or": [{"workflow_type": "ai_extraction"}, {"workflow_type": {"$exists": False}}],
    }
    if user.company_id:
        wf_query["company_id"] = user.company_id
    workflows = list(workflows_collection().find(wf_query))
    workflows.sort(
        key=lambda item: item.get("created_at") or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )
    workflow = workflows[0] if workflows else None

    if workflow and (workflow.get("levels") or []):
        approval_levels = [
            {
                "level": int(lvl.get("level") or idx),
                "name": str(lvl.get("name") or f"Level {idx}"),
                "approver_id": str(lvl.get("approver_id") or ""),
                "approver_name": str(lvl.get("approver_name") or lvl.get("approver") or ""),
                "status": "pending",
                "acted_at": None,
                "comment": "",
            }
            for idx, lvl in enumerate(workflow.get("levels") or [], start=1)
        ]
        approval_doc = {
            "company_id": user.company_id,
            "workflow_id": str(workflow["_id"]),
            "workflow_name": str(workflow.get("name") or ""),
            "project_id": project_id,
            "project_name": str(workflow.get("project_name") or ""),
            "folder_id": folder_id,
            "folder_name": str(workflow.get("folder_name") or doc.get("folder_name") or ""),
            "file_id": file_id,
            "file_name": str(doc.get("name") or ""),
            "file_version": str(doc.get("version") or "1.0"),
            "fields": updated_fields,
            "levels": approval_levels,
            "current_level": 1,
            "status": "pending",
            "submitted_by": user.id,
            "submitted_by_name": user.name or user.email,
            "submitted_at": now,
            "updated_at": now,
        }
        approval_res = approvals_collection().insert_one(approval_doc)
        dms_files_collection().update_one(
            {"_id": oid},
            {
                "$set": {
                    "ai_extraction.fields": updated_fields,
                    "ai_extraction.saved": False,
                    "ai_extraction.approval_status": "pending_approval",
                    "ai_extraction.approval_id": str(approval_res.inserted_id),
                    "ai_extraction.rejection_reason": "",
                    "ai_extraction.updated_at": now,
                }
            },
        )
    else:
        dms_files_collection().update_one(
            {"_id": oid},
            {
                "$set": {
                    "ai_extraction.fields": updated_fields,
                    "ai_extraction.saved": True,
                    "ai_extraction.approval_status": "approved",
                    "ai_extraction.saved_at": now,
                    "ai_extraction.saved_by": user.id,
                "ai_extraction.saved_by_name": user.name or user.email,
                "ai_extraction.updated_at": now,
            }
        },
    )
    updated_doc = dms_files_collection().find_one({"_id": oid}) or doc
    return serialize_file(
        updated_doc,
        has_workflow=bool(workflow and (workflow.get("levels") or [])),
    )


def list_files(
    project_id: str,
    *,
    folder_id: str | None,
    user: CurrentUser,
) -> list[dict[str, Any]]:
    _get_project_or_404(project_id, user)
    scope = _scope_filter(user)
    query: dict[str, Any] = {"project_id": project_id, **scope}
    if folder_id:
        query["folder_id"] = folder_id

    folder_names: dict[str, str] = {}
    for f in dms_folders_collection().find({"project_id": project_id, **scope}, {"name": 1}):
        folder_names[str(f["_id"])] = str(f.get("name") or "")

    wf_query: dict[str, Any] = {
        "project_id": project_id,
        "$or": [{"workflow_type": "ai_extraction"}, {"workflow_type": {"$exists": False}}],
    }
    if user.company_id:
        wf_query["company_id"] = user.company_id
    workflow_folder_ids = {
        str(wf.get("folder_id") or "")
        for wf in workflows_collection().find(wf_query, {"folder_id": 1, "levels": 1})
        if wf.get("levels")
    }

    files = list(dms_files_collection().find(query))
    files.sort(
        key=lambda item: item.get("created_at") or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )
    return [
        serialize_file(
            item,
            folder_name=folder_names.get(str(item.get("folder_id") or ""), ""),
            has_workflow=str(item.get("folder_id") or "") in workflow_folder_ids,
        )
        for item in files
    ]


async def upload_files(
    project_id: str,
    *,
    folder_id: str,
    files: list[UploadFile],
    user: CurrentUser,
) -> list[dict[str, Any]]:
    _get_project_or_404(project_id, user, write=True)
    foid = _parse_oid(folder_id, "folder id")
    scope = _scope_filter(user)
    folder = dms_folders_collection().find_one({"_id": foid, "project_id": project_id, **scope})
    if not folder:
        raise HTTPException(status_code=404, detail="Selected folder not found.")

    if not files:
        raise HTTPException(status_code=400, detail="Please select at least one file to upload.")

    target_dir = UPLOAD_ROOT / project_id / folder_id
    target_dir.mkdir(parents=True, exist_ok=True)

    saved_docs: list[dict[str, Any]] = []
    folder_name = str(folder.get("name") or "")
    ai_enabled = _folder_has_ai(folder)

    upload_wf_query: dict[str, Any] = {
        "project_id": project_id,
        "folder_id": folder_id,
        "workflow_type": "folder_upload",
    }
    if user.company_id:
        upload_wf_query["company_id"] = user.company_id
    upload_workflows = list(workflows_collection().find(upload_wf_query))
    upload_workflows.sort(
        key=lambda item: item.get("created_at") or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )
    upload_workflow = upload_workflows[0] if upload_workflows and upload_workflows[0].get("levels") else None

    for upload in files:
        raw = await upload.read()
        if len(raw) > MAX_FILE_BYTES:
            raise HTTPException(
                status_code=400,
                detail=f'File "{upload.filename}" exceeds the 50 MB limit.',
            )
        original_name = (upload.filename or "untitled").strip() or "untitled"
        unique_name = f"{uuid.uuid4().hex}_{_safe_filename(original_name)}"
        dest = target_dir / unique_name
        dest.write_bytes(raw)

        now = _now()
        content_type = upload.content_type or "application/octet-stream"
        uploader_name = user.name or user.email
        initial_version = {
            "version": "1.0",
            "name": original_name,
            "content_type": content_type,
            "size_bytes": len(raw),
            "storage_path": str(dest),
            "uploaded_by": user.id,
            "uploaded_by_name": uploader_name,
            "created_at": now,
        }
        doc: dict[str, Any] = {
            **scope,
            "project_id": project_id,
            "folder_id": folder_id,
            "folder_name": folder_name,
            "name": original_name,
            "version": "1.0",
            "version_number": 1,
            "versions": [initial_version],
            "content_type": content_type,
            "size_bytes": len(raw),
            "storage_path": str(dest),
            "uploaded_by": user.id,
            "uploaded_by_name": uploader_name,
            "created_at": now,
        }
        if upload_workflow:
            doc["upload_status"] = "pending_approval"
        elif ai_enabled:
            doc["ai_extraction"] = _pending_extraction("1.0")
        result = dms_files_collection().insert_one(doc)
        doc["_id"] = result.inserted_id
        if upload_workflow:
            approval_levels = [
                {
                    "level": int(lvl.get("level") or idx),
                    "name": str(lvl.get("name") or f"Level {idx}"),
                    "approver_id": str(lvl.get("approver_id") or ""),
                    "approver_name": str(lvl.get("approver_name") or lvl.get("approver") or ""),
                    "status": "pending",
                    "acted_at": None,
                    "comment": "",
                }
                for idx, lvl in enumerate(upload_workflow.get("levels") or [], start=1)
            ]
            approvals_collection().insert_one(
                {
                    "company_id": user.company_id,
                    "approval_type": "folder_upload",
                    "workflow_id": str(upload_workflow["_id"]),
                    "workflow_name": str(upload_workflow.get("name") or ""),
                    "project_id": project_id,
                    "project_name": str(upload_workflow.get("project_name") or ""),
                    "folder_id": folder_id,
                    "folder_name": str(upload_workflow.get("folder_name") or folder_name),
                    "file_id": str(doc["_id"]),
                    "file_name": original_name,
                    "file_version": "1.0",
                    "fields": [],
                    "levels": approval_levels,
                    "current_level": 1,
                    "status": "pending",
                    "submitted_by": user.id,
                    "submitted_by_name": uploader_name,
                    "submitted_at": now,
                    "updated_at": now,
                }
            )
        saved_docs.append(
            {
                **serialize_file(doc, folder_name=folder_name),
                "pending_upload_approval": Boolean(upload_workflow) if False else bool(upload_workflow),
            }
        )

    return saved_docs


async def upload_file_version(
    file_id: str,
    *,
    file: UploadFile,
    user: CurrentUser,
) -> dict[str, Any]:
    oid = _parse_oid(file_id, "file id")
    scope = _scope_filter(user)
    doc = dms_files_collection().find_one({"_id": oid, **scope})
    if not doc:
        raise HTTPException(status_code=404, detail="File not found.")
    require_project_access(user, str(doc.get("project_id") or ""), write=True)

    raw = await file.read()
    if len(raw) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f'File "{file.filename}" exceeds the 50 MB limit.',
        )

    existing_versions: list[dict[str, Any]] = list(doc.get("versions") or [])
    if not existing_versions:
        existing_versions = [
            {
                "version": str(doc.get("version") or "1.0"),
                "name": str(doc.get("name") or "untitled"),
                "content_type": str(doc.get("content_type") or "application/octet-stream"),
                "size_bytes": int(doc.get("size_bytes") or 0),
                "storage_path": str(doc.get("storage_path") or ""),
                "uploaded_by": str(doc.get("uploaded_by") or ""),
                "uploaded_by_name": str(doc.get("uploaded_by_name") or ""),
                "created_at": doc.get("created_at") or _now(),
            }
        ]

    current_num = int(doc.get("version_number") or len(existing_versions) or 1)
    next_num = current_num + 1
    next_version = f"{next_num}.0"

    project_id = str(doc.get("project_id") or "")
    folder_id = str(doc.get("folder_id") or "")
    target_dir = UPLOAD_ROOT / project_id / folder_id
    target_dir.mkdir(parents=True, exist_ok=True)

    original_name = (file.filename or doc.get("name") or "untitled").strip() or "untitled"
    unique_name = f"{uuid.uuid4().hex}_{_safe_filename(original_name)}"
    dest = target_dir / unique_name
    dest.write_bytes(raw)

    now = _now()
    content_type = file.content_type or "application/octet-stream"
    uploader_name = user.name or user.email
    new_entry = {
        "version": next_version,
        "name": original_name,
        "content_type": content_type,
        "size_bytes": len(raw),
        "storage_path": str(dest),
        "uploaded_by": user.id,
        "uploaded_by_name": uploader_name,
        "created_at": now,
    }
    updated_versions = [*existing_versions, new_entry]
    updates: dict[str, Any] = {
        "version": next_version,
        "version_number": next_num,
        "versions": updated_versions,
        "content_type": content_type,
        "size_bytes": len(raw),
        "storage_path": str(dest),
        "uploaded_by": user.id,
        "uploaded_by_name": uploader_name,
        "updated_at": now,
    }
    folder = dms_folders_collection().find_one({"_id": ObjectId(folder_id)})
    if _folder_has_ai(folder):
        updates["ai_extraction"] = _pending_extraction(next_version)

    dms_files_collection().update_one({"_id": oid}, {"$set": updates})
    updated_doc = dms_files_collection().find_one({"_id": oid}) or doc
    return serialize_file(updated_doc)


def get_file_for_download(
    file_id: str,
    user: CurrentUser,
    *,
    version: str | None = None,
) -> tuple[Path, str, str]:
    oid = _parse_oid(file_id, "file id")
    doc = dms_files_collection().find_one({"_id": oid, **_scope_filter(user)})
    if not doc:
        raise HTTPException(status_code=404, detail="File not found.")
    require_project_access(user, str(doc.get("project_id") or ""))

    target_path = str(doc.get("storage_path") or "")
    target_name = str(doc.get("name") or "download")
    target_type = str(doc.get("content_type") or "application/octet-stream")

    if version:
        raw_versions = doc.get("versions") or []
        matched = next((v for v in raw_versions if str(v.get("version")) == version), None)
        if matched:
            target_path = str(matched.get("storage_path") or target_path)
            target_name = str(matched.get("name") or target_name)
            target_type = str(matched.get("content_type") or target_type)
        elif version != str(doc.get("version") or "1.0"):
            raise HTTPException(status_code=404, detail=f"Version {version} not found.")

    path = Path(target_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File content is missing on disk.")
    return path, target_name, target_type


_PREVIEW_CSS = """
body {
  margin: 0;
  padding: 28px 36px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  color: #182321;
  background: #f4f7f6;
  line-height: 1.6;
}
.doc-page {
  max-width: 860px;
  margin: 0 auto;
  background: #ffffff;
  border: 1px solid #e1e8e6;
  border-radius: 10px;
  padding: 40px 48px;
  box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04);
}
h1, h2, h3, h4 { color: #0f172a; margin-top: 1.2em; margin-bottom: 0.45em; }
p { margin: 0.45em 0; white-space: pre-wrap; }
table {
  border-collapse: collapse;
  width: 100%;
  margin: 16px 0;
  font-size: 13.5px;
  background: #ffffff;
}
th, td {
  border: 1px solid #d9e3e0;
  padding: 8px 10px;
  text-align: left;
  vertical-align: top;
}
th {
  background: #eef6f4;
  font-weight: 600;
  color: #0f4c45;
}
tr:nth-child(even) td { background: #fafdfc; }
.sheet-wrap {
  background: #ffffff;
  border: 1px solid #e1e8e6;
  border-radius: 10px;
  padding: 20px 24px;
  margin-bottom: 24px;
  overflow-x: auto;
}
.sheet-title {
  margin: 0 0 12px;
  font-size: 15px;
  font-weight: 700;
  color: #0f766e;
}
.slide-card {
  max-width: 920px;
  margin: 0 auto 24px;
  background: #ffffff;
  border: 1px solid #dbe5e2;
  border-radius: 12px;
  padding: 32px 40px;
  min-height: 360px;
  box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
}
.slide-num {
  font-size: 12px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #0f766e;
  margin-bottom: 12px;
}
"""


def _wrap_html(title: str, body: str) -> str:
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title>"
        f"<style>{_PREVIEW_CSS}</style>"
        f"</head><body>{body}</body></html>"
    )


def _render_docx_html(path: Path, filename: str) -> str:
    from docx import Document  # type: ignore[import-untyped]
    from docx.oxml.table import CT_Tbl  # type: ignore[import-untyped]
    from docx.oxml.text.paragraph import CT_P  # type: ignore[import-untyped]
    from docx.table import Table  # type: ignore[import-untyped]
    from docx.text.paragraph import Paragraph  # type: ignore[import-untyped]

    doc = Document(str(path))
    parts: list[str] = []

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            p = Paragraph(child, doc)
            style_name = (p.style.name or "").lower() if p.style else ""
            run_html: list[str] = []
            for run in p.runs:
                text = html.escape(run.text)
                if not text:
                    continue
                if run.bold:
                    text = f"<strong>{text}</strong>"
                if run.italic:
                    text = f"<em>{text}</em>"
                if run.underline:
                    text = f"<u>{text}</u>"
                run_html.append(text)
            content = "".join(run_html) or html.escape(p.text)
            if not content.strip():
                continue
            if "heading 1" in style_name or style_name == "title":
                parts.append(f"<h1>{content}</h1>")
            elif "heading 2" in style_name or style_name == "subtitle":
                parts.append(f"<h2>{content}</h2>")
            elif "heading 3" in style_name:
                parts.append(f"<h3>{content}</h3>")
            else:
                parts.append(f"<p>{content}</p>")
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, doc)
            rows_html: list[str] = []
            for idx, row in enumerate(tbl.rows):
                tag = "th" if idx == 0 else "td"
                cells = "".join(
                    f"<{tag}>{html.escape(cell.text.strip())}</{tag}>" for cell in row.cells
                )
                rows_html.append(f"<tr>{cells}</tr>")
            parts.append(f"<table>{''.join(rows_html)}</table>")

    body = f"<div class='doc-page'>{''.join(parts) or '<p>(Empty document)</p>'}</div>"
    return _wrap_html(filename, body)


def _render_xlsx_html(path: Path, filename: str) -> str:
    import openpyxl  # type: ignore[import-untyped]

    wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
    sections: list[str] = []
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        rows_html: list[str] = []
        for r_idx, row in enumerate(ws.iter_rows(values_only=True)):
            if r_idx >= 500:
                break
            if not any(cell is not None and str(cell).strip() != "" for cell in row):
                continue
            tag = "th" if r_idx == 0 else "td"
            cells = "".join(
                f"<{tag}>{html.escape('' if cell is None else str(cell))}</{tag}>"
                for cell in row
            )
            rows_html.append(f"<tr>{cells}</tr>")
        table_html = (
            f"<table>{''.join(rows_html)}</table>"
            if rows_html
            else "<p>(Empty sheet)</p>"
        )
        sections.append(
            f"<div class='sheet-wrap'>"
            f"<div class='sheet-title'>{html.escape(sheet_name)}</div>"
            f"{table_html}</div>"
        )
    wb.close()
    return _wrap_html(filename, "".join(sections) or "<div class='doc-page'><p>(Empty workbook)</p></div>")


def _render_csv_html(path: Path, filename: str) -> str:
    rows_html: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        for r_idx, row in enumerate(reader):
            if r_idx >= 500:
                break
            tag = "th" if r_idx == 0 else "td"
            cells = "".join(f"<{tag}>{html.escape(cell)}</{tag}>" for cell in row)
            rows_html.append(f"<tr>{cells}</tr>")
    body = (
        f"<div class='sheet-wrap'><table>{''.join(rows_html)}</table></div>"
        if rows_html
        else "<div class='doc-page'><p>(Empty CSV)</p></div>"
    )
    return _wrap_html(filename, body)


def _render_pptx_html(path: Path, filename: str) -> str:
    ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
    cards: list[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        slide_names = [
            name
            for name in zf.namelist()
            if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)
        ]
        slide_names.sort(key=lambda n: int(re.search(r"(\d+)\.xml$", n).group(1)))  # type: ignore[union-attr]
        for idx, slide_name in enumerate(slide_names, start=1):
            root = ET.fromstring(zf.read(slide_name))
            paragraphs: list[str] = []
            for p_el in root.findall(".//a:p", ns):
                texts = [t.text or "" for t in p_el.findall(".//a:t", ns)]
                line = "".join(texts).strip()
                if line:
                    paragraphs.append(line)
            if paragraphs:
                title_html = f"<h2>{html.escape(paragraphs[0])}</h2>"
                rest_html = "".join(f"<p>{html.escape(line)}</p>" for line in paragraphs[1:])
                content = title_html + rest_html
            else:
                content = "<p>(No text on this slide)</p>"
            cards.append(
                f"<div class='slide-card'>"
                f"<div class='slide-num'>Slide {idx} of {len(slide_names)}</div>"
                f"{content}</div>"
            )
    return _wrap_html(filename, "".join(cards) or "<div class='doc-page'><p>(Empty presentation)</p></div>")


def render_office_preview_html(path: Path, filename: str) -> str | None:
    ext = Path(filename).suffix.lower() or path.suffix.lower()
    try:
        if ext == ".docx":
            return _render_docx_html(path, filename)
        if ext in {".xlsx", ".xlsm"}:
            return _render_xlsx_html(path, filename)
        if ext == ".csv":
            return _render_csv_html(path, filename)
        if ext == ".pptx":
            return _render_pptx_html(path, filename)
    except Exception:  # noqa: BLE001
        return None
    return None


def delete_file(file_id: str, user: CurrentUser) -> None:
    oid = _parse_oid(file_id, "file id")
    doc = dms_files_collection().find_one({"_id": oid, **_scope_filter(user)})
    if not doc:
        raise HTTPException(status_code=404, detail="File not found.")
    require_project_access(user, str(doc.get("project_id") or ""), write=True)
    paths_to_remove: set[str] = set()
    if doc.get("storage_path"):
        paths_to_remove.add(str(doc["storage_path"]))
    for v in doc.get("versions") or []:
        if v.get("storage_path"):
            paths_to_remove.add(str(v["storage_path"]))
    for storage_path in paths_to_remove:
        try:
            Path(storage_path).unlink(missing_ok=True)
        except OSError:
            pass
    dms_files_collection().delete_one({"_id": oid})
