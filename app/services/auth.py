"""Authentication helpers: password hashing, JWT, admin bootstrap."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from bson import ObjectId
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from passlib.context import CryptContext

from app.config import Settings, get_settings
from app.services.mongo import companies_collection, users_collection

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
security = HTTPBearer(auto_error=False)

ROLE_ADMIN = "admin"
ROLE_MEMBER = "member"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain: str, hashed: str) -> bool:
    try:
        return pwd_context.verify(plain, hashed)
    except Exception:  # noqa: BLE001
        return False


def create_access_token(*, user_id: str, email: str, role: str, settings: Settings) -> str:
    expire = _now() + timedelta(hours=max(1, int(settings.jwt_expire_hours)))
    payload = {
        "sub": user_id,
        "email": email,
        "role": role,
        "exp": expire,
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm="HS256")


def serialize_user(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(doc["_id"]),
        "email": doc.get("email"),
        "name": doc.get("name") or "",
        "role": doc.get("role") or ROLE_MEMBER,
        "employee_id": doc.get("employee_id"),
        "job_title": doc.get("job_title") or "",
        "user_type": doc.get("user_type") or "",
        "company_id": doc.get("company_id"),
        "company_name": doc.get("company_name"),
        "created_at": (
            doc["created_at"].isoformat()
            if isinstance(doc.get("created_at"), datetime)
            else doc.get("created_at")
        ),
    }


def is_user_company_stopped(user: dict[str, Any]) -> bool:
    """Return True if the user belongs to a company that has been stopped or deleted."""
    if user.get("role") == ROLE_ADMIN:
        return False
    company_id = user.get("company_id")
    if not company_id:
        return False
    try:
        oid = ObjectId(str(company_id))
    except Exception:  # noqa: BLE001
        return True
    company = companies_collection().find_one({"_id": oid}, {"status": 1})
    if not company:
        return True
    return str(company.get("status") or "active") == "stopped"


def ensure_admin_user(settings: Settings | None = None) -> dict[str, Any]:
    """Create or sync the env-configured admin account."""
    settings = settings or get_settings()
    email = (settings.admin_email or "").strip().lower()
    password = settings.admin_password or ""
    if not email or not password:
        raise RuntimeError("ADMIN_EMAIL and ADMIN_PASSWORD must be configured.")

    collection = users_collection()
    existing = collection.find_one({"email": email})
    if existing:
        # Keep admin password in sync with env for bootstrap convenience.
        updates: dict[str, Any] = {"role": ROLE_ADMIN}
        if not verify_password(password, str(existing.get("password_hash") or "")):
            updates["password_hash"] = hash_password(password)
        if updates:
            collection.update_one({"_id": existing["_id"]}, {"$set": updates})
            existing = collection.find_one({"_id": existing["_id"]}) or existing
        return existing

    doc = {
        "email": email,
        "name": "Admin",
        "role": ROLE_ADMIN,
        "password_hash": hash_password(password),
        "created_at": _now(),
        "created_by": None,
    }
    result = collection.insert_one(doc)
    doc["_id"] = result.inserted_id
    return doc


def authenticate_user(email: str, password: str) -> dict[str, Any] | None:
    ensure_admin_user()
    normalized = email.strip().lower()
    user = users_collection().find_one({"email": normalized})
    if not user:
        return None
    if not verify_password(password, str(user.get("password_hash") or "")):
        return None
    return user


def get_user_by_id(user_id: str) -> dict[str, Any] | None:
    try:
        oid = ObjectId(user_id)
    except Exception:  # noqa: BLE001
        return None
    return users_collection().find_one({"_id": oid})


def create_member(
    *,
    email: str,
    password: str,
    name: str,
    created_by: str,
) -> dict[str, Any]:
    ensure_admin_user()
    normalized = email.strip().lower()
    if not normalized or "@" not in normalized:
        raise HTTPException(status_code=400, detail="A valid email is required.")
    if len(password) < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters.")

    collection = users_collection()
    if collection.find_one({"email": normalized}):
        raise HTTPException(status_code=409, detail="A user with this email already exists.")

    doc = {
        "email": normalized,
        "name": (name or "").strip() or normalized.split("@")[0],
        "role": ROLE_MEMBER,
        "password_hash": hash_password(password),
        "created_at": _now(),
        "created_by": created_by,
    }
    result = collection.insert_one(doc)
    doc["_id"] = result.inserted_id
    return doc


def list_members() -> list[dict[str, Any]]:
    ensure_admin_user()
    cursor = users_collection().find({"role": ROLE_MEMBER})
    members = list(cursor)
    members.sort(
        key=lambda item: item.get("created_at") or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )
    return [serialize_user(item) for item in members]


def delete_member(member_id: str) -> None:
    try:
        oid = ObjectId(member_id)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="Invalid member id.") from exc

    user = users_collection().find_one({"_id": oid})
    if not user:
        raise HTTPException(status_code=404, detail="Member not found.")
    if user.get("role") == ROLE_ADMIN:
        raise HTTPException(status_code=400, detail="Cannot delete the admin account.")
    users_collection().delete_one({"_id": oid})


class CurrentUser:
    def __init__(
        self,
        *,
        id: str,
        email: str,
        role: str,
        name: str = "",
        user_type: str = "",
        company_id: str | None = None,
        company_name: str | None = None,
    ) -> None:
        self.id = id
        self.email = email
        self.role = role
        self.name = name
        self.user_type = user_type
        self.company_id = company_id
        self.company_name = company_name

    @property
    def is_admin(self) -> bool:
        return self.role == ROLE_ADMIN


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
    settings: Settings = Depends(get_settings),
) -> CurrentUser:
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = credentials.credentials
    try:
        payload = jwt.decode(token, settings.jwt_secret, algorithms=["HS256"])
        user_id = str(payload.get("sub") or "")
        email = str(payload.get("email") or "")
        role = str(payload.get("role") or ROLE_MEMBER)
    except JWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    user = get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=401, detail="User no longer exists.")
    if is_user_company_stopped(user):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Your company account has been stopped. Please contact your administrator.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return CurrentUser(
        id=str(user["_id"]),
        email=str(user.get("email") or email),
        role=str(user.get("role") or role),
        name=str(user.get("name") or ""),
        user_type=str(user.get("user_type") or ""),
        company_id=user.get("company_id"),
        company_name=user.get("company_name"),
    )


def require_admin(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    if not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required.")
    return user


def owner_query(user: CurrentUser) -> dict[str, Any]:
    """Mongo filter: admin sees all; members see only their own records."""
    if user.is_admin:
        return {}
    return {"owner_id": user.id}


def assert_owner_or_admin(record: dict[str, Any] | None, user: CurrentUser) -> None:
    if not record:
        raise HTTPException(status_code=404, detail="Not found.")
    if user.is_admin:
        return
    if str(record.get("owner_id") or "") != user.id:
        raise HTTPException(status_code=404, detail="Not found.")
