"""Auth and admin member-management routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.config import get_settings
from app.services.audit_service import (
    MODULE_ADMIN,
    MODULE_AUTHENTICATION,
    log_audit_event,
)
from app.services.auth import (
    CurrentUser,
    authenticate_user,
    create_access_token,
    create_member,
    delete_member,
    get_current_user,
    is_user_company_stopped,
    list_members,
    require_admin,
    serialize_user,
)
from app.services.rbac import get_my_access

router = APIRouter(prefix="/api/auth", tags=["auth"])
admin_router = APIRouter(prefix="/api/admin", tags=["admin"])


class LoginRequest(BaseModel):
    email: str = Field(min_length=3)
    password: str = Field(min_length=1)


class CreateMemberRequest(BaseModel):
    email: str = Field(min_length=3)
    password: str = Field(min_length=8)
    name: str = ""


@router.post("/login")
def login(payload: LoginRequest) -> dict[str, Any]:
    user = authenticate_user(payload.email, payload.password)
    if not user:
        log_audit_event(
            user_id="",
            user_email=payload.email.strip().lower(),
            module=MODULE_AUTHENTICATION,
            action="LOGIN",
            status="FAILURE",
            details={"reason": "invalid_credentials"},
        )
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    if is_user_company_stopped(user):
        log_audit_event(
            user_id=str(user["_id"]),
            user_email=str(user.get("email") or ""),
            module=MODULE_AUTHENTICATION,
            action="LOGIN",
            status="FAILURE",
            details={"reason": "company_stopped", "company_id": str(user.get("company_id") or "")},
        )
        raise HTTPException(
            status_code=403,
            detail="Your company account has been stopped. Please contact your administrator.",
        )
    settings = get_settings()
    token = create_access_token(
        user_id=str(user["_id"]),
        email=str(user.get("email") or ""),
        role=str(user.get("role") or "member"),
        settings=settings,
    )
    log_audit_event(
        user_id=str(user["_id"]),
        user_email=str(user.get("email") or ""),
        module=MODULE_AUTHENTICATION,
        action="LOGIN",
        status="SUCCESS",
        details={"role": str(user.get("role") or "member")},
    )
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": serialize_user(user),
    }


@router.get("/me")
def me(user: CurrentUser = Depends(get_current_user)) -> dict[str, Any]:
    return {
        "id": user.id,
        "email": user.email,
        "name": user.name,
        "role": user.role,
        "user_type": user.user_type or None,
        "company_id": user.company_id,
        "company_name": user.company_name,
        "access": get_my_access(user),
    }


@admin_router.get("/members")
def admin_list_members(_: CurrentUser = Depends(require_admin)) -> dict[str, Any]:
    return {"items": list_members()}


@admin_router.post("/members")
def admin_create_member(
    payload: CreateMemberRequest,
    admin: CurrentUser = Depends(require_admin),
) -> dict[str, Any]:
    try:
        member = create_member(
            email=payload.email,
            password=payload.password,
            name=payload.name,
            created_by=admin.id,
        )
    except HTTPException as exc:
        log_audit_event(
            user_id=admin.id,
            user_email=admin.email,
            module=MODULE_ADMIN,
            action="CREATE_MEMBER",
            status="FAILURE",
            details={"email": payload.email, "detail": str(exc.detail)},
        )
        raise
    except Exception as exc:  # noqa: BLE001
        log_audit_event(
            user_id=admin.id,
            user_email=admin.email,
            module=MODULE_ADMIN,
            action="CREATE_MEMBER",
            status="FAILURE",
            details={"email": payload.email, "error": str(exc)},
        )
        raise

    log_audit_event(
        user_id=admin.id,
        user_email=admin.email,
        module=MODULE_ADMIN,
        action="CREATE_MEMBER",
        status="SUCCESS",
        details={"member_id": str(member.get("_id") or ""), "email": str(member.get("email") or "")},
    )
    return {"ok": True, "user": serialize_user(member)}


@admin_router.delete("/members/{member_id}")
def admin_delete_member(
    member_id: str,
    admin: CurrentUser = Depends(require_admin),
) -> dict[str, Any]:
    try:
        delete_member(member_id)
    except HTTPException as exc:
        log_audit_event(
            user_id=admin.id,
            user_email=admin.email,
            module=MODULE_ADMIN,
            action="DELETE_MEMBER",
            status="FAILURE",
            details={"member_id": member_id, "detail": str(exc.detail)},
        )
        raise
    except Exception as exc:  # noqa: BLE001
        log_audit_event(
            user_id=admin.id,
            user_email=admin.email,
            module=MODULE_ADMIN,
            action="DELETE_MEMBER",
            status="FAILURE",
            details={"member_id": member_id, "error": str(exc)},
        )
        raise

    log_audit_event(
        user_id=admin.id,
        user_email=admin.email,
        module=MODULE_ADMIN,
        action="DELETE_MEMBER",
        status="SUCCESS",
        details={"member_id": member_id},
    )
    return {"ok": True, "id": member_id}
