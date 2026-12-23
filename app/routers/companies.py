"""Super Admin company management routes."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from app.services.audit_service import MODULE_ADMIN, log_audit_event
from app.services.auth import CurrentUser, get_current_user, require_admin
from app.services.usage import get_company_usage, get_platform_overview, get_workspace_overview
from app.services.companies import (
    create_company,
    create_company_user,
    delete_company,
    delete_company_user,
    encode_logo_data_url,
    get_company_detail,
    list_companies,
    list_company_users,
    set_company_status,
    update_company,
    update_company_user,
)

router = APIRouter(prefix="/api/admin/companies", tags=["admin-companies"])


class UpdateCompanyStatusRequest(BaseModel):
    status: str = Field(pattern="^(active|stopped)$")


class CreateCompanyUserRequest(BaseModel):
    employee_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    email: str = Field(min_length=3)
    password: str = Field(min_length=8)
    job_title: str = ""
    user_type: str = "Client Admin"


class UpdateCompanyUserRequest(BaseModel):
    employee_id: str | None = None
    name: str | None = None
    email: str | None = None
    job_title: str | None = None
    user_type: str | None = None
    password: str | None = None


@router.get("")
def admin_list_companies(_: CurrentUser = Depends(require_admin)) -> dict[str, Any]:
    return {"items": list_companies()}


@router.get("/overview")
def admin_platform_overview(_: CurrentUser = Depends(require_admin)) -> dict[str, Any]:
    return {"overview": get_platform_overview()}


@router.get("/{company_id}")
def admin_get_company(
    company_id: str,
    _: CurrentUser = Depends(require_admin),
) -> dict[str, Any]:
    return {"company": get_company_detail(company_id)}


@router.post("")
async def admin_create_company(
    name: str = Form(...),
    logo: UploadFile | None = File(None),
    admin: CurrentUser = Depends(require_admin),
) -> dict[str, Any]:
    logo_data_url: str | None = None
    if logo is not None and logo.filename:
        raw = await logo.read()
        if raw:
            logo_data_url = encode_logo_data_url(raw, logo.content_type)

    try:
        company = create_company(name=name, logo_data_url=logo_data_url, created_by=admin.id)
    except HTTPException as exc:
        log_audit_event(
            user_id=admin.id,
            user_email=admin.email,
            module=MODULE_ADMIN,
            action="CREATE_COMPANY",
            status="FAILURE",
            details={"name": name, "detail": str(exc.detail)},
        )
        raise

    log_audit_event(
        user_id=admin.id,
        user_email=admin.email,
        module=MODULE_ADMIN,
        action="CREATE_COMPANY",
        status="SUCCESS",
        details={"company_id": company["id"], "name": company["name"]},
    )
    return {"ok": True, "company": company}


@router.patch("/{company_id}")
async def admin_update_company(
    company_id: str,
    name: str = Form(...),
    remove_logo: bool = Form(False),
    logo: UploadFile | None = File(None),
    admin: CurrentUser = Depends(require_admin),
) -> dict[str, Any]:
    logo_data_url: str | None = None
    if logo is not None and logo.filename:
        raw = await logo.read()
        if raw:
            logo_data_url = encode_logo_data_url(raw, logo.content_type)

    company = update_company(
        company_id,
        name=name,
        logo_data_url=logo_data_url,
        remove_logo=remove_logo,
    )
    log_audit_event(
        user_id=admin.id,
        user_email=admin.email,
        module=MODULE_ADMIN,
        action="UPDATE_COMPANY",
        status="SUCCESS",
        details={"company_id": company_id, "name": company["name"]},
    )
    return {"ok": True, "company": company}


@router.patch("/{company_id}/status")
def admin_update_company_status(
    company_id: str,
    payload: UpdateCompanyStatusRequest,
    admin: CurrentUser = Depends(require_admin),
) -> dict[str, Any]:
    company = set_company_status(company_id, payload.status)
    log_audit_event(
        user_id=admin.id,
        user_email=admin.email,
        module=MODULE_ADMIN,
        action="UPDATE_COMPANY_STATUS",
        status="SUCCESS",
        details={"company_id": company_id, "status": payload.status},
    )
    return {"ok": True, "company": company}


@router.delete("/{company_id}")
def admin_delete_company(
    company_id: str,
    admin: CurrentUser = Depends(require_admin),
) -> dict[str, Any]:
    delete_company(company_id)
    log_audit_event(
        user_id=admin.id,
        user_email=admin.email,
        module=MODULE_ADMIN,
        action="DELETE_COMPANY",
        status="SUCCESS",
        details={"company_id": company_id},
    )
    return {"ok": True, "id": company_id}


@router.get("/{company_id}/usage")
def admin_get_company_usage(
    company_id: str,
    start: date | None = Query(default=None),
    end: date | None = Query(default=None),
    _: CurrentUser = Depends(require_admin),
) -> dict[str, Any]:
    if start and end and end < start:
        raise HTTPException(status_code=400, detail="End date must be on or after start date")
    start_dt = datetime.combine(start, time.min, tzinfo=timezone.utc) if start else None
    end_dt = datetime.combine(end, time.min, tzinfo=timezone.utc) + timedelta(days=1) if end else None
    return {"usage": get_company_usage(company_id, start_dt, end_dt)}


@router.get("/{company_id}/users")
def admin_list_company_users(
    company_id: str,
    _: CurrentUser = Depends(require_admin),
) -> dict[str, Any]:
    return {"items": list_company_users(company_id)}


@router.post("/{company_id}/users")
def admin_create_company_user(
    company_id: str,
    payload: CreateCompanyUserRequest,
    admin: CurrentUser = Depends(require_admin),
) -> dict[str, Any]:
    try:
        user = create_company_user(
            company_id,
            email=payload.email,
            password=payload.password,
            name=payload.name,
            employee_id=payload.employee_id,
            job_title=payload.job_title,
            user_type=payload.user_type,
            created_by=admin.id,
        )
    except HTTPException as exc:
        log_audit_event(
            user_id=admin.id,
            user_email=admin.email,
            module=MODULE_ADMIN,
            action="CREATE_COMPANY_USER",
            status="FAILURE",
            details={"company_id": company_id, "email": payload.email, "detail": str(exc.detail)},
        )
        raise

    log_audit_event(
        user_id=admin.id,
        user_email=admin.email,
        module=MODULE_ADMIN,
        action="CREATE_COMPANY_USER",
        status="SUCCESS",
        details={
            "company_id": company_id,
            "user_id": user["id"],
            "employee_id": user.get("employee_id"),
            "email": user["email"],
        },
    )
    return {"ok": True, "user": user}


@router.patch("/{company_id}/users/{user_id}")
def admin_update_company_user(
    company_id: str,
    user_id: str,
    payload: UpdateCompanyUserRequest,
    admin: CurrentUser = Depends(require_admin),
) -> dict[str, Any]:
    user = update_company_user(
        company_id,
        user_id,
        employee_id=payload.employee_id,
        name=payload.name,
        email=payload.email,
        job_title=payload.job_title,
        user_type=payload.user_type,
        password=payload.password,
    )
    log_audit_event(
        user_id=admin.id,
        user_email=admin.email,
        module=MODULE_ADMIN,
        action="UPDATE_COMPANY_USER",
        status="SUCCESS",
        details={"company_id": company_id, "user_id": user_id},
    )
    return {"ok": True, "user": user}


@router.delete("/{company_id}/users/{user_id}")
def admin_delete_company_user(
    company_id: str,
    user_id: str,
    admin: CurrentUser = Depends(require_admin),
) -> dict[str, Any]:
    delete_company_user(company_id, user_id)
    log_audit_event(
        user_id=admin.id,
        user_email=admin.email,
        module=MODULE_ADMIN,
        action="DELETE_COMPANY_USER",
        status="SUCCESS",
        details={"company_id": company_id, "user_id": user_id},
    )
    return {"ok": True, "id": user_id}


workspace_users_router = APIRouter(prefix="/api/workspace/users", tags=["workspace-users"])


def _require_client_admin(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    if not user.company_id or (user.user_type != "Client Admin" and user.role != "admin"):
        raise HTTPException(status_code=403, detail="Client Admin access required.")
    return user


@workspace_users_router.get("/overview")
def workspace_overview(
    client_admin: CurrentUser = Depends(_require_client_admin),
) -> dict[str, Any]:
    return get_workspace_overview(str(client_admin.company_id))


@workspace_users_router.get("")
def workspace_list_users(
    client_admin: CurrentUser = Depends(_require_client_admin),
) -> dict[str, Any]:
    company_id = str(client_admin.company_id)
    return {
        "company": get_company_detail(company_id),
        "items": list_company_users(company_id),
    }


@workspace_users_router.post("")
def workspace_create_user(
    payload: CreateCompanyUserRequest,
    client_admin: CurrentUser = Depends(_require_client_admin),
) -> dict[str, Any]:
    company_id = str(client_admin.company_id)
    created = create_company_user(
        company_id,
        employee_id=payload.employee_id,
        name=payload.name,
        email=payload.email,
        password=payload.password,
        job_title=payload.job_title,
        user_type="Standard User",
        created_by=client_admin.id,
    )
    log_audit_event(
        user_id=client_admin.id,
        user_email=client_admin.email,
        module=MODULE_ADMIN,
        action="CREATE_COMPANY_USER",
        status="SUCCESS",
        details={"company_id": company_id, "user_id": created["id"], "email": created["email"]},
    )
    return {"ok": True, "user": created}


@workspace_users_router.patch("/{user_id}")
def workspace_update_user(
    user_id: str,
    payload: UpdateCompanyUserRequest,
    client_admin: CurrentUser = Depends(_require_client_admin),
) -> dict[str, Any]:
    company_id = str(client_admin.company_id)
    updated = update_company_user(
        company_id,
        user_id,
        employee_id=payload.employee_id,
        name=payload.name,
        email=payload.email,
        job_title=payload.job_title,
        user_type="Standard User",
        password=payload.password,
    )
    log_audit_event(
        user_id=client_admin.id,
        user_email=client_admin.email,
        module=MODULE_ADMIN,
        action="UPDATE_COMPANY_USER",
        status="SUCCESS",
        details={"company_id": company_id, "user_id": user_id},
    )
    return {"ok": True, "user": updated}


@workspace_users_router.delete("/{user_id}")
def workspace_delete_user(
    user_id: str,
    client_admin: CurrentUser = Depends(_require_client_admin),
) -> dict[str, Any]:
    if user_id == client_admin.id:
        raise HTTPException(status_code=400, detail="You cannot delete your own account.")
    company_id = str(client_admin.company_id)
    delete_company_user(company_id, user_id)
    log_audit_event(
        user_id=client_admin.id,
        user_email=client_admin.email,
        module=MODULE_ADMIN,
        action="DELETE_COMPANY_USER",
        status="SUCCESS",
        details={"company_id": company_id, "user_id": user_id},
    )
    return {"ok": True, "id": user_id}
