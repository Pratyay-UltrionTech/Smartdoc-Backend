"""Audit Trail read APIs — listing and summary for governance visibility."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.services.audit_service import audit_summary, list_audit_logs
from app.services.auth import CurrentUser, get_current_user

router = APIRouter(prefix="/api/audit", tags=["audit-trail"])


@router.get("/logs")
def get_audit_logs(
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=20, ge=1, le=100),
    action: str | None = Query(default=None),
    module: str | None = Query(default=None),
    user: CurrentUser = Depends(get_current_user),
) -> dict:
    return list_audit_logs(
        page=page,
        limit=limit,
        action=action,
        module=module,
        user_id=user.id,
        is_admin=user.is_admin,
    )


@router.get("/summary")
def get_audit_summary(
    user: CurrentUser = Depends(get_current_user),
) -> dict:
    return audit_summary(user_id=user.id, is_admin=user.is_admin)
