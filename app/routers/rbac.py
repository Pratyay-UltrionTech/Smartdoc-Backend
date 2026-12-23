"""Client Admin RBAC routes: assign tool, project, and workflow access."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.services.audit_service import MODULE_ADMIN, log_audit_event
from app.services.auth import CurrentUser, get_current_user
from app.services.rbac import (
    CLIENT_ADMIN,
    get_rbac_overview,
    set_ai_access,
    set_project_access,
    set_tool_access,
    set_workflow_access,
)

router = APIRouter(prefix="/api/workspace/rbac", tags=["workspace-rbac"])


class ReadWrite(BaseModel):
    read: bool = False
    write: bool = False


class ToolAccessRequest(BaseModel):
    access: dict[str, bool]


class ReadWriteAccessRequest(BaseModel):
    access: dict[str, ReadWrite]


def _require_client_admin(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    if not user.company_id or user.user_type != CLIENT_ADMIN:
        raise HTTPException(status_code=403, detail="Client Admin access required.")
    return user


def _audit(user: CurrentUser, action: str, details: dict[str, Any]) -> None:
    log_audit_event(
        user_id=user.id,
        user_email=user.email,
        module=MODULE_ADMIN,
        action=action,
        status="SUCCESS",
        details={"company_id": user.company_id, **details},
    )


@router.get("")
def rbac_overview(client_admin: CurrentUser = Depends(_require_client_admin)) -> dict[str, Any]:
    return get_rbac_overview(str(client_admin.company_id))


@router.put("/tools/{tool_key}")
def rbac_set_tool(
    tool_key: str,
    payload: ToolAccessRequest,
    client_admin: CurrentUser = Depends(_require_client_admin),
) -> dict[str, Any]:
    set_tool_access(str(client_admin.company_id), tool_key, payload.access, client_admin.id)
    _audit(client_admin, "UPDATE_TOOL_ACCESS", {"tool": tool_key})
    return {"ok": True}


@router.put("/projects/{project_id}")
def rbac_set_project(
    project_id: str,
    payload: ReadWriteAccessRequest,
    client_admin: CurrentUser = Depends(_require_client_admin),
) -> dict[str, Any]:
    access = {uid: rw.model_dump() for uid, rw in payload.access.items()}
    set_project_access(str(client_admin.company_id), project_id, access, client_admin.id)
    _audit(client_admin, "UPDATE_PROJECT_ACCESS", {"project_id": project_id})
    return {"ok": True}


@router.put("/ai")
def rbac_set_ai(
    payload: ToolAccessRequest,
    client_admin: CurrentUser = Depends(_require_client_admin),
) -> dict[str, Any]:
    set_ai_access(str(client_admin.company_id), payload.access, client_admin.id)
    _audit(client_admin, "UPDATE_AI_ACCESS", {})
    return {"ok": True}


@router.put("/workflow")
def rbac_set_workflow(
    payload: ReadWriteAccessRequest,
    client_admin: CurrentUser = Depends(_require_client_admin),
) -> dict[str, Any]:
    access = {uid: rw.model_dump() for uid, rw in payload.access.items()}
    set_workflow_access(str(client_admin.company_id), access, client_admin.id)
    _audit(client_admin, "UPDATE_WORKFLOW_ACCESS", {})
    return {"ok": True}
