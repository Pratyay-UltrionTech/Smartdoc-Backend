from datetime import datetime, timezone
from typing import Any

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import HTTPException

from app.services.auth import CurrentUser
from app.services.mongo import (
    dms_folders_collection,
    dms_projects_collection,
    workflows_collection,
)
from app.services.rbac import list_project_approvers, workflow_access


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: Any) -> str | None:
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value) if value else None


def _parse_oid(value: str, label: str = "id") -> ObjectId:
    try:
        return ObjectId(value)
    except (InvalidId, TypeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid {label}.") from exc


def _scope_filter(user: CurrentUser) -> dict[str, Any]:
    if user.company_id:
        return {"company_id": user.company_id}
    return {"company_id": None}


def _require_access(user: CurrentUser, *, write: bool = False) -> None:
    access = workflow_access(user)
    if write and not access["write"]:
        raise HTTPException(status_code=403, detail="You do not have write access to workflows.")
    if not access["read"]:
        raise HTTPException(status_code=403, detail="You do not have access to workflows.")


def serialize_workflow(doc: dict[str, Any]) -> dict[str, Any]:
    raw_levels = doc.get("levels") or []
    levels = []
    for idx, item in enumerate(raw_levels, start=1):
        if isinstance(item, dict):
            approver_name = str(item.get("approver_name") or item.get("approver") or "")
            levels.append(
                {
                    "level": int(item.get("level") or idx),
                    "name": str(item.get("name") or f"Level {idx}"),
                    "approver_id": str(item.get("approver_id") or ""),
                    "approver_name": approver_name,
                    "approver": approver_name,
                }
            )
    return {
        "id": str(doc["_id"]),
        "name": str(doc.get("name") or ""),
        "description": str(doc.get("description") or ""),
        "workflow_type": str(doc.get("workflow_type") or "ai_extraction"),
        "project_id": str(doc.get("project_id") or ""),
        "project_name": str(doc.get("project_name") or ""),
        "folder_id": str(doc.get("folder_id") or ""),
        "folder_name": str(doc.get("folder_name") or ""),
        "levels": levels,
        "level_count": len(levels),
        "created_by_name": str(doc.get("created_by_name") or ""),
        "created_at": _iso(doc.get("created_at")),
    }


def list_workflows(user: CurrentUser) -> list[dict[str, Any]]:
    _require_access(user, write=False)
    docs = list(workflows_collection().find(_scope_filter(user)))
    docs.sort(
        key=lambda item: item.get("created_at") or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )
    return [serialize_workflow(doc) for doc in docs]


def get_project_approvers(project_id: str, user: CurrentUser) -> list[dict[str, Any]]:
    _require_access(user, write=False)
    if not user.company_id:
        return []
    poid = _parse_oid(project_id, "project id")
    project = dms_projects_collection().find_one({"_id": poid, **_scope_filter(user)})
    if not project:
        raise HTTPException(status_code=404, detail="Project not found.")
    return list_project_approvers(str(user.company_id), project_id)


def create_workflow(
    *,
    name: str,
    description: str,
    workflow_type: str = "ai_extraction",
    project_id: str,
    folder_id: str,
    levels: list[dict[str, Any]],
    user: CurrentUser,
) -> dict[str, Any]:
    _require_access(user, write=True)
    cleaned_type = workflow_type if workflow_type in ("ai_extraction", "folder_upload") else "ai_extraction"
    cleaned_name = (name or "").strip()
    if not cleaned_name:
        raise HTTPException(status_code=400, detail="Workflow name is required.")

    scope = _scope_filter(user)
    poid = _parse_oid(project_id, "project id")
    project = dms_projects_collection().find_one({"_id": poid, **scope})
    if not project:
        raise HTTPException(status_code=404, detail="Selected project not found.")

    foid = _parse_oid(folder_id, "folder id")
    folder = dms_folders_collection().find_one({"_id": foid, "project_id": project_id, **scope})
    if not folder:
        raise HTTPException(status_code=404, detail="Selected folder not found.")
    if cleaned_type == "ai_extraction" and not folder.get("ai_config"):
        raise HTTPException(
            status_code=400,
            detail="Selected folder does not have AI enabled. Enable AI on the folder first.",
        )

    approvers_by_id = (
        {a["id"]: a for a in list_project_approvers(str(user.company_id), project_id)}
        if user.company_id
        else {}
    )

    cleaned_levels: list[dict[str, Any]] = []
    for idx, item in enumerate(levels or [], start=1):
        level_name = str(item.get("name") or "").strip() or f"Level {idx}"
        approver_id = str(item.get("approver_id") or "").strip()
        approver_name = str(item.get("approver_name") or item.get("approver") or "").strip()
        if approver_id:
            matched = approvers_by_id.get(approver_id)
            if not matched:
                raise HTTPException(
                    status_code=400,
                    detail=f"Selected approver for Level {idx} does not have access to this project.",
                )
            approver_name = matched["name"]
        if not approver_id and not approver_name:
            raise HTTPException(status_code=400, detail=f"Please select an approver for Level {idx}.")
        cleaned_levels.append(
            {
                "level": idx,
                "name": level_name[:120],
                "approver_id": approver_id,
                "approver_name": approver_name[:120],
            }
        )
    if not cleaned_levels:
        raise HTTPException(status_code=400, detail="Add at least one approval level.")

    doc = {
        "company_id": user.company_id,
        "name": cleaned_name[:120],
        "description": (description or "").strip()[:500],
        "workflow_type": cleaned_type,
        "project_id": project_id,
        "project_name": str(project.get("name") or ""),
        "folder_id": folder_id,
        "folder_name": str(folder.get("name") or ""),
        "levels": cleaned_levels,
        "created_by": user.id,
        "created_by_name": user.name or user.email,
        "created_at": _now(),
    }
    result = workflows_collection().insert_one(doc)
    doc["_id"] = result.inserted_id
    return serialize_workflow(doc)


def update_workflow(
    workflow_id: str,
    *,
    name: str,
    description: str,
    workflow_type: str = "ai_extraction",
    project_id: str,
    folder_id: str,
    levels: list[dict[str, Any]],
    user: CurrentUser,
) -> dict[str, Any]:
    _require_access(user, write=True)
    cleaned_type = workflow_type if workflow_type in ("ai_extraction", "folder_upload") else "ai_extraction"
    oid = _parse_oid(workflow_id, "workflow id")
    scope = _scope_filter(user)
    existing = workflows_collection().find_one({"_id": oid, **scope})
    if not existing:
        raise HTTPException(status_code=404, detail="Workflow not found.")

    cleaned_name = (name or "").strip()
    if not cleaned_name:
        raise HTTPException(status_code=400, detail="Workflow name is required.")

    poid = _parse_oid(project_id, "project id")
    project = dms_projects_collection().find_one({"_id": poid, **scope})
    if not project:
        raise HTTPException(status_code=404, detail="Selected project not found.")

    foid = _parse_oid(folder_id, "folder id")
    folder = dms_folders_collection().find_one({"_id": foid, "project_id": project_id, **scope})
    if not folder:
        raise HTTPException(status_code=404, detail="Selected folder not found.")
    if cleaned_type == "ai_extraction" and not folder.get("ai_config"):
        raise HTTPException(
            status_code=400,
            detail="Selected folder does not have AI enabled. Enable AI on the folder first.",
        )

    approvers_by_id = (
        {a["id"]: a for a in list_project_approvers(str(user.company_id), project_id)}
        if user.company_id
        else {}
    )

    cleaned_levels: list[dict[str, Any]] = []
    for idx, item in enumerate(levels or [], start=1):
        level_name = str(item.get("name") or "").strip() or f"Level {idx}"
        approver_id = str(item.get("approver_id") or "").strip()
        approver_name = str(item.get("approver_name") or item.get("approver") or "").strip()
        if approver_id:
            matched = approvers_by_id.get(approver_id)
            if not matched:
                raise HTTPException(
                    status_code=400,
                    detail=f"Selected approver for Level {idx} does not have access to this project.",
                )
            approver_name = matched["name"]
        if not approver_id and not approver_name:
            raise HTTPException(status_code=400, detail=f"Please select an approver for Level {idx}.")
        cleaned_levels.append(
            {
                "level": idx,
                "name": level_name[:120],
                "approver_id": approver_id,
                "approver_name": approver_name[:120],
            }
        )
    if not cleaned_levels:
        raise HTTPException(status_code=400, detail="Add at least one approval level.")

    workflows_collection().update_one(
        {"_id": oid},
        {
            "$set": {
                "name": cleaned_name[:120],
                "description": (description or "").strip()[:500],
                "workflow_type": cleaned_type,
                "project_id": project_id,
                "project_name": str(project.get("name") or ""),
                "folder_id": folder_id,
                "folder_name": str(folder.get("name") or ""),
                "levels": cleaned_levels,
                "updated_at": _now(),
            }
        },
    )
    updated = workflows_collection().find_one({"_id": oid}) or existing
    return serialize_workflow(updated)


def delete_workflow(workflow_id: str, user: CurrentUser) -> None:
    _require_access(user, write=True)
    oid = _parse_oid(workflow_id, "workflow id")
    res = workflows_collection().delete_one({"_id": oid, **_scope_filter(user)})
    if res.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Workflow not found.")
