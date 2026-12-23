"""Company-scoped role-based access control.

Standard Users have no access until a Client Admin grants it. Client Admins
have full access unless an explicit entry revokes it. Super Admins and users
without a company are never restricted.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from bson import ObjectId
from fastapi import HTTPException

from app.services.auth import CurrentUser
from app.services.mongo import dms_projects_collection, rbac_collection, users_collection

CLIENT_ADMIN = "Client Admin"

TOOLS: list[dict[str, str]] = [
    {"key": "document-intelligence", "name": "Document Intelligence"},
    {"key": "universal-documents", "name": "Universal Document Intelligence"},
    {"key": "analytics", "name": "Analytics"},
    {"key": "intelligent-qna", "name": "Intelligent Document Q&A"},
    {"key": "document-comparison", "name": "Document Comparison"},
    {"key": "pii-detector", "name": "Sensitive Data Detection"},
    {"key": "audit-trail", "name": "Activity Log"},
    {"key": "batch-processing", "name": "Bulk Processing"},
]
TOOL_KEYS = {tool["key"] for tool in TOOLS}

FULL = {"read": True, "write": True}
NONE = {"read": False, "write": False}


def _get_doc(company_id: str) -> dict[str, Any]:
    return rbac_collection().find_one({"company_id": company_id}) or {}


def _is_unrestricted(user: CurrentUser) -> bool:
    return user.is_admin or not user.company_id


def _is_client_admin(user_type: str | None) -> bool:
    return (user_type or "") == CLIENT_ADMIN


def _normalize_rw(value: Any) -> dict[str, bool]:
    if not isinstance(value, dict):
        return dict(NONE)
    write = bool(value.get("write"))
    return {"read": bool(value.get("read")) or write, "write": write}


def _tool_allowed(doc: dict[str, Any], tool_key: str, user_id: str, user_type: str) -> bool:
    entry = (doc.get("tools") or {}).get(tool_key) or {}
    if user_id in entry:
        return bool(entry[user_id])
    return _is_client_admin(user_type)


def _rw_for(entries: dict[str, Any], user_id: str, user_type: str) -> dict[str, bool]:
    if user_id in entries:
        return _normalize_rw(entries[user_id])
    return dict(FULL) if _is_client_admin(user_type) else dict(NONE)


def project_access(user: CurrentUser, project_id: str) -> dict[str, bool]:
    if _is_unrestricted(user):
        return dict(FULL)
    doc = _get_doc(str(user.company_id))
    entries = (doc.get("projects") or {}).get(project_id) or {}
    return _rw_for(entries, user.id, user.user_type)


def list_project_approvers(company_id: str, project_id: str) -> list[dict[str, Any]]:
    """Return company users who have read, write, or both access to a project."""
    doc = _get_doc(company_id)
    entries = (doc.get("projects") or {}).get(project_id) or {}
    result: list[dict[str, Any]] = []
    for u in _company_users(company_id):
        rw = _rw_for(entries, u["id"], u["user_type"])
        if rw["read"] or rw["write"]:
            result.append({**u, "read": rw["read"], "write": rw["write"]})
    return result


def workflow_access(user: CurrentUser) -> dict[str, bool]:
    if _is_unrestricted(user):
        return dict(FULL)
    doc = _get_doc(str(user.company_id))
    return _rw_for(doc.get("workflow") or {}, user.id, user.user_type)


def can_configure_ai(user: CurrentUser) -> bool:
    if _is_unrestricted(user):
        return True
    if not _is_client_admin(user.user_type):
        return False
    return bool((_get_doc(str(user.company_id)).get("ai") or {}).get(user.id))


def require_ai_config_access(user: CurrentUser) -> None:
    if not can_configure_ai(user):
        raise HTTPException(status_code=403, detail="You don't have permission to configure AI.")


def require_project_access(user: CurrentUser, project_id: str, *, write: bool = False) -> None:
    access = project_access(user, project_id)
    if write and not access["write"]:
        raise HTTPException(status_code=403, detail="You have read-only access to this project.")
    if not access["read"]:
        raise HTTPException(status_code=404, detail="Project not found.")


def get_my_access(user: CurrentUser) -> dict[str, Any]:
    if _is_unrestricted(user):
        return {
            "restricted": False,
            "tools": sorted(TOOL_KEYS),
            "workflow": dict(FULL),
            "ai_config": True,
        }
    doc = _get_doc(str(user.company_id))
    return {
        "restricted": True,
        "tools": [t["key"] for t in TOOLS if _tool_allowed(doc, t["key"], user.id, user.user_type)],
        "workflow": _rw_for(doc.get("workflow") or {}, user.id, user.user_type),
        "ai_config": _is_client_admin(user.user_type) and bool((doc.get("ai") or {}).get(user.id)),
    }


def _company_users(company_id: str) -> list[dict[str, Any]]:
    users = list(
        users_collection().find(
            {"company_id": company_id},
            {"name": 1, "email": 1, "user_type": 1, "employee_id": 1},
        )
    )
    users.sort(key=lambda u: (0 if _is_client_admin(u.get("user_type")) else 1, str(u.get("name") or "")))
    return [
        {
            "id": str(u["_id"]),
            "name": str(u.get("name") or u.get("email") or ""),
            "email": str(u.get("email") or ""),
            "user_type": str(u.get("user_type") or "Standard User"),
        }
        for u in users
    ]


def get_rbac_overview(company_id: str) -> dict[str, Any]:
    doc = _get_doc(company_id)
    users = _company_users(company_id)

    tools = []
    for tool in TOOLS:
        tools.append(
            {
                **tool,
                "access": {
                    u["id"]: _tool_allowed(doc, tool["key"], u["id"], u["user_type"]) for u in users
                },
            }
        )

    projects = []
    project_docs = list(dms_projects_collection().find({"company_id": company_id}, {"name": 1}))
    project_docs.sort(key=lambda p: str(p.get("name") or "").lower())
    stored_projects = doc.get("projects") or {}
    for project in project_docs:
        pid = str(project["_id"])
        entries = stored_projects.get(pid) or {}
        projects.append(
            {
                "id": pid,
                "name": str(project.get("name") or ""),
                "access": {u["id"]: _rw_for(entries, u["id"], u["user_type"]) for u in users},
            }
        )

    workflow_entries = doc.get("workflow") or {}
    ai_entries = doc.get("ai") or {}
    return {
        "users": users,
        "tools": tools,
        "projects": projects,
        "workflow": {u["id"]: _rw_for(workflow_entries, u["id"], u["user_type"]) for u in users},
        "ai": {
            u["id"]: bool(ai_entries.get(u["id"]))
            for u in users
            if _is_client_admin(u["user_type"])
        },
    }


def _valid_user_ids(company_id: str) -> set[str]:
    return {u["id"] for u in _company_users(company_id)}


def _save(company_id: str, field: str, value: dict[str, Any], updated_by: str) -> None:
    rbac_collection().update_one(
        {"company_id": company_id},
        {
            "$set": {
                field: value,
                "updated_by": updated_by,
                "updated_at": datetime.now(timezone.utc),
            },
            "$setOnInsert": {"company_id": company_id},
        },
        upsert=True,
    )


def set_tool_access(
    company_id: str, tool_key: str, access: dict[str, bool], updated_by: str
) -> None:
    if tool_key not in TOOL_KEYS:
        raise HTTPException(status_code=404, detail="Unknown tool.")
    valid = _valid_user_ids(company_id)
    cleaned = {uid: bool(allowed) for uid, allowed in access.items() if uid in valid}
    _save(company_id, f"tools.{tool_key}", cleaned, updated_by)


def set_project_access(
    company_id: str, project_id: str, access: dict[str, Any], updated_by: str
) -> None:
    try:
        oid = ObjectId(project_id)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="Invalid project id.") from exc
    if not dms_projects_collection().find_one({"_id": oid, "company_id": company_id}):
        raise HTTPException(status_code=404, detail="Project not found.")
    valid = _valid_user_ids(company_id)
    cleaned = {uid: _normalize_rw(rw) for uid, rw in access.items() if uid in valid}
    _save(company_id, f"projects.{project_id}", cleaned, updated_by)


def set_workflow_access(company_id: str, access: dict[str, Any], updated_by: str) -> None:
    valid = _valid_user_ids(company_id)
    cleaned = {uid: _normalize_rw(rw) for uid, rw in access.items() if uid in valid}
    _save(company_id, "workflow", cleaned, updated_by)


def set_ai_access(company_id: str, access: dict[str, bool], updated_by: str) -> None:
    client_admin_ids = {
        u["id"] for u in _company_users(company_id) if _is_client_admin(u["user_type"])
    }
    cleaned = {uid: bool(allowed) for uid, allowed in access.items() if uid in client_admin_ids}
    _save(company_id, "ai", cleaned, updated_by)


def remove_project(company_id: str, project_id: str) -> None:
    rbac_collection().update_one(
        {"company_id": company_id}, {"$unset": {f"projects.{project_id}": ""}}
    )
