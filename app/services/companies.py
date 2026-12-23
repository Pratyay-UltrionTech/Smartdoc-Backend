"""Company management service for Super Admin."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
from typing import Any

from bson import ObjectId
from fastapi import HTTPException

from app.services.auth import ROLE_ADMIN, ROLE_MEMBER, hash_password, serialize_user
from app.services.mongo import companies_collection, users_collection

STATUS_ACTIVE = "active"
STATUS_STOPPED = "stopped"
MAX_LOGO_BYTES = 2 * 1024 * 1024  # 2 MB
ALLOWED_LOGO_MIME_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "image/gif",
    "image/svg+xml",
}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_object_id(value: str, label: str = "id") -> ObjectId:
    try:
        return ObjectId(value)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid {label}.") from exc


def encode_logo_data_url(content: bytes, content_type: str | None) -> str:
    if len(content) > MAX_LOGO_BYTES:
        raise HTTPException(status_code=400, detail="Company logo must be 2 MB or smaller.")
    mime = (content_type or "").strip().lower()
    if mime not in ALLOWED_LOGO_MIME_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Unsupported logo format. Please upload PNG, JPG, WEBP, GIF, or SVG.",
        )
    encoded = base64.b64encode(content).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def serialize_company(doc: dict[str, Any], *, user_count: int = 0) -> dict[str, Any]:
    status_value = str(doc.get("status") or STATUS_ACTIVE)
    return {
        "id": str(doc["_id"]),
        "name": str(doc.get("name") or ""),
        "logo_data_url": doc.get("logo_data_url"),
        "status": status_value,
        "is_active": status_value == STATUS_ACTIVE,
        "user_count": user_count,
        "created_at": (
            doc["created_at"].isoformat()
            if isinstance(doc.get("created_at"), datetime)
            else doc.get("created_at")
        ),
    }


def get_company_by_id(company_id: str) -> dict[str, Any] | None:
    try:
        oid = ObjectId(company_id)
    except Exception:  # noqa: BLE001
        return None
    return companies_collection().find_one({"_id": oid})


def get_company_detail(company_id: str) -> dict[str, Any]:
    oid = _parse_object_id(company_id, "company id")
    company = companies_collection().find_one({"_id": oid})
    if not company:
        raise HTTPException(status_code=404, detail="Company not found.")
    user_count = users_collection().count_documents({"company_id": str(oid)})
    return serialize_company(company, user_count=user_count)


def create_company(
    *,
    name: str,
    logo_data_url: str | None,
    created_by: str,
) -> dict[str, Any]:
    cleaned_name = (name or "").strip()
    if not cleaned_name:
        raise HTTPException(status_code=400, detail="Company name is required.")

    collection = companies_collection()
    existing = collection.find_one({"name_lower": cleaned_name.lower()})
    if existing:
        raise HTTPException(status_code=409, detail="A company with this name already exists.")

    doc: dict[str, Any] = {
        "name": cleaned_name,
        "name_lower": cleaned_name.lower(),
        "logo_data_url": logo_data_url,
        "status": STATUS_ACTIVE,
        "created_at": _now(),
        "created_by": created_by,
    }
    result = collection.insert_one(doc)
    doc["_id"] = result.inserted_id
    return serialize_company(doc, user_count=0)


def list_companies() -> list[dict[str, Any]]:
    companies = list(companies_collection().find({}))
    companies.sort(
        key=lambda item: item.get("created_at") or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )

    counts: dict[str, int] = {}
    for user in users_collection().find({"company_id": {"$exists": True, "$ne": None}}, {"company_id": 1}):
        cid = str(user.get("company_id") or "")
        if cid:
            counts[cid] = counts.get(cid, 0) + 1

    return [serialize_company(item, user_count=counts.get(str(item["_id"]), 0)) for item in companies]


def update_company(
    company_id: str,
    *,
    name: str,
    logo_data_url: str | None = None,
    remove_logo: bool = False,
) -> dict[str, Any]:
    oid = _parse_object_id(company_id, "company id")
    collection = companies_collection()
    existing = collection.find_one({"_id": oid})
    if not existing:
        raise HTTPException(status_code=404, detail="Company not found.")

    cleaned_name = (name or "").strip()
    if not cleaned_name:
        raise HTTPException(status_code=400, detail="Company name is required.")

    duplicate = collection.find_one({"name_lower": cleaned_name.lower(), "_id": {"$ne": oid}})
    if duplicate:
        raise HTTPException(status_code=409, detail="A company with this name already exists.")

    updates: dict[str, Any] = {
        "name": cleaned_name,
        "name_lower": cleaned_name.lower(),
        "updated_at": _now(),
    }
    if logo_data_url is not None:
        updates["logo_data_url"] = logo_data_url
    elif remove_logo:
        updates["logo_data_url"] = None

    collection.update_one({"_id": oid}, {"$set": updates})
    if cleaned_name != existing.get("name"):
        users_collection().update_many(
            {"company_id": str(oid)},
            {"$set": {"company_name": cleaned_name}},
        )

    updated = collection.find_one({"_id": oid}) or {**existing, **updates}
    user_count = users_collection().count_documents({"company_id": str(oid)})
    return serialize_company(updated, user_count=user_count)


def set_company_status(company_id: str, new_status: str) -> dict[str, Any]:
    if new_status not in {STATUS_ACTIVE, STATUS_STOPPED}:
        raise HTTPException(status_code=400, detail="Status must be 'active' or 'stopped'.")

    oid = _parse_object_id(company_id, "company id")
    collection = companies_collection()
    existing = collection.find_one({"_id": oid})
    if not existing:
        raise HTTPException(status_code=404, detail="Company not found.")

    collection.update_one({"_id": oid}, {"$set": {"status": new_status, "updated_at": _now()}})
    updated = collection.find_one({"_id": oid}) or {**existing, "status": new_status}
    user_count = users_collection().count_documents({"company_id": str(oid)})
    return serialize_company(updated, user_count=user_count)


def delete_company(company_id: str) -> None:
    oid = _parse_object_id(company_id, "company id")
    collection = companies_collection()
    existing = collection.find_one({"_id": oid})
    if not existing:
        raise HTTPException(status_code=404, detail="Company not found.")

    users_collection().delete_many({"company_id": str(oid), "role": {"$ne": ROLE_ADMIN}})
    collection.delete_one({"_id": oid})


def list_company_users(company_id: str) -> list[dict[str, Any]]:
    oid = _parse_object_id(company_id, "company id")
    if not companies_collection().find_one({"_id": oid}):
        raise HTTPException(status_code=404, detail="Company not found.")

    users = list(users_collection().find({"company_id": str(oid)}))
    users.sort(
        key=lambda item: item.get("created_at") or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )
    return [serialize_user(item) for item in users]


def create_company_user(
    company_id: str,
    *,
    email: str,
    password: str,
    name: str,
    employee_id: str,
    job_title: str = "",
    user_type: str = "Client Admin",
    created_by: str,
) -> dict[str, Any]:
    oid = _parse_object_id(company_id, "company id")
    company = companies_collection().find_one({"_id": oid})
    if not company:
        raise HTTPException(status_code=404, detail="Company not found.")

    normalized_email = (email or "").strip().lower()
    cleaned_name = (name or "").strip()
    cleaned_emp_id = (employee_id or "").strip()
    cleaned_job_title = (job_title or "").strip()

    if not normalized_email or "@" not in normalized_email:
        raise HTTPException(status_code=400, detail="A valid email is required.")
    if len(password or "") < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters.")
    if not cleaned_name:
        raise HTTPException(status_code=400, detail="User name is required.")
    if not cleaned_emp_id:
        raise HTTPException(status_code=400, detail="User ID is required.")

    users = users_collection()
    if users.find_one({"email": normalized_email}):
        raise HTTPException(status_code=409, detail="A user with this email already exists.")
    if users.find_one({"company_id": str(oid), "employee_id": cleaned_emp_id}):
        raise HTTPException(
            status_code=409,
            detail="A user with this ID already exists in this company.",
        )

    doc: dict[str, Any] = {
        "email": normalized_email,
        "name": cleaned_name,
        "employee_id": cleaned_emp_id,
        "job_title": cleaned_job_title,
        "user_type": (user_type or "Client Admin").strip() or "Client Admin",
        "company_id": str(oid),
        "company_name": str(company.get("name") or ""),
        "role": ROLE_MEMBER,
        "password_hash": hash_password(password),
        "created_at": _now(),
        "created_by": created_by,
    }
    result = users.insert_one(doc)
    doc["_id"] = result.inserted_id
    return serialize_user(doc)


def update_company_user(
    company_id: str,
    user_id: str,
    *,
    employee_id: str | None = None,
    name: str | None = None,
    email: str | None = None,
    job_title: str | None = None,
    user_type: str | None = None,
    password: str | None = None,
) -> dict[str, Any]:
    company_oid = _parse_object_id(company_id, "company id")
    user_oid = _parse_object_id(user_id, "user id")

    users = users_collection()
    existing = users.find_one({"_id": user_oid, "company_id": str(company_oid)})
    if not existing:
        raise HTTPException(status_code=404, detail="Company user not found.")

    updates: dict[str, Any] = {"updated_at": _now()}

    if employee_id is not None:
        cleaned_emp_id = employee_id.strip()
        if not cleaned_emp_id:
            raise HTTPException(status_code=400, detail="Employee ID is required.")
        if cleaned_emp_id != existing.get("employee_id") and users.find_one(
            {"company_id": str(company_oid), "employee_id": cleaned_emp_id, "_id": {"$ne": user_oid}}
        ):
            raise HTTPException(
                status_code=409,
                detail="A user with this ID already exists in this company.",
            )
        updates["employee_id"] = cleaned_emp_id

    if name is not None:
        cleaned_name = name.strip()
        if not cleaned_name:
            raise HTTPException(status_code=400, detail="Name is required.")
        updates["name"] = cleaned_name

    if email is not None:
        normalized_email = email.strip().lower()
        if not normalized_email or "@" not in normalized_email:
            raise HTTPException(status_code=400, detail="A valid email is required.")
        if normalized_email != existing.get("email") and users.find_one(
            {"email": normalized_email, "_id": {"$ne": user_oid}}
        ):
            raise HTTPException(status_code=409, detail="A user with this email already exists.")
        updates["email"] = normalized_email

    if job_title is not None:
        updates["job_title"] = job_title.strip()

    if user_type is not None:
        updates["user_type"] = user_type.strip() or "Client Admin"

    if password:
        if len(password) < 8:
            raise HTTPException(status_code=400, detail="Password must be at least 8 characters.")
        updates["password_hash"] = hash_password(password)

    users.update_one({"_id": user_oid}, {"$set": updates})
    updated = users.find_one({"_id": user_oid}) or {**existing, **updates}
    return serialize_user(updated)


def delete_company_user(company_id: str, user_id: str) -> None:
    company_oid = _parse_object_id(company_id, "company id")
    user_oid = _parse_object_id(user_id, "user id")

    user = users_collection().find_one({"_id": user_oid, "company_id": str(company_oid)})
    if not user:
        raise HTTPException(status_code=404, detail="Company user not found.")
    if user.get("role") == ROLE_ADMIN:
        raise HTTPException(status_code=400, detail="Cannot delete an admin account.")
    users_collection().delete_one({"_id": user_oid})
