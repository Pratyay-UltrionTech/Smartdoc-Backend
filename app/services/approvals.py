from datetime import datetime, timezone
from typing import Any

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import HTTPException

from app.services.auth import CurrentUser
from app.services.mongo import (
    approvals_collection,
    dms_files_collection,
    dms_folders_collection,
)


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


def serialize_approval(doc: dict[str, Any], user: CurrentUser) -> dict[str, Any]:
    levels = doc.get("levels") or []
    current_level = int(doc.get("current_level") or 1)
    status = str(doc.get("status") or "pending")

    can_act = False
    my_level = None
    for lvl in levels:
        if str(lvl.get("approver_id") or "") == user.id:
            my_level = int(lvl.get("level") or 0)
            if status == "pending" and my_level == current_level and lvl.get("status") == "pending":
                can_act = True

    return {
        "id": str(doc["_id"]),
        "approval_type": str(doc.get("approval_type") or "ai_extraction"),
        "workflow_id": str(doc.get("workflow_id") or ""),
        "workflow_name": str(doc.get("workflow_name") or ""),
        "project_id": str(doc.get("project_id") or ""),
        "project_name": str(doc.get("project_name") or ""),
        "folder_id": str(doc.get("folder_id") or ""),
        "folder_name": str(doc.get("folder_name") or ""),
        "file_id": str(doc.get("file_id") or ""),
        "file_name": str(doc.get("file_name") or ""),
        "file_version": str(doc.get("file_version") or "1.0"),
        "fields": doc.get("fields") or [],
        "levels": [
            {
                "level": int(lvl.get("level") or idx),
                "name": str(lvl.get("name") or f"Level {idx}"),
                "approver_id": str(lvl.get("approver_id") or ""),
                "approver_name": str(lvl.get("approver_name") or ""),
                "status": str(lvl.get("status") or "pending"),
                "acted_at": _iso(lvl.get("acted_at")),
                "comment": str(lvl.get("comment") or ""),
            }
            for idx, lvl in enumerate(levels, start=1)
        ],
        "current_level": current_level,
        "my_level": my_level,
        "status": status,
        "can_act": can_act,
        "submitted_by_name": str(doc.get("submitted_by_name") or ""),
        "submitted_at": _iso(doc.get("submitted_at")),
        "updated_at": _iso(doc.get("updated_at")),
    }


def list_my_approvals(user: CurrentUser) -> list[dict[str, Any]]:
    query: dict[str, Any] = {"levels.approver_id": user.id}
    if user.company_id:
        query["company_id"] = user.company_id
    docs = list(approvals_collection().find(query))
    docs.sort(
        key=lambda item: item.get("updated_at") or item.get("submitted_at") or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )
    items = [serialize_approval(doc, user) for doc in docs]
    items.sort(key=lambda item: (0 if item["can_act"] else 1))
    return items


def get_approval(approval_id: str, user: CurrentUser) -> dict[str, Any]:
    oid = _parse_oid(approval_id, "approval id")
    query: dict[str, Any] = {"_id": oid, "levels.approver_id": user.id}
    if user.company_id:
        query["company_id"] = user.company_id
    doc = approvals_collection().find_one(query)
    if not doc:
        raise HTTPException(status_code=404, detail="Approval request not found.")
    return serialize_approval(doc, user)


def decide_approval(
    approval_id: str,
    *,
    decision: str,
    comment: str,
    fields: list[dict[str, Any]] | None = None,
    user: CurrentUser,
) -> tuple[dict[str, Any], str | None]:
    if decision not in ("approve", "reject"):
        raise HTTPException(status_code=400, detail="Decision must be 'approve' or 'reject'.")

    oid = _parse_oid(approval_id, "approval id")
    query: dict[str, Any] = {"_id": oid}
    if user.company_id:
        query["company_id"] = user.company_id
    doc = approvals_collection().find_one(query)
    if not doc:
        raise HTTPException(status_code=404, detail="Approval request not found.")
    if doc.get("status") != "pending":
        raise HTTPException(status_code=400, detail="This approval request is already completed.")

    levels = list(doc.get("levels") or [])
    current_level = int(doc.get("current_level") or 1)
    idx = current_level - 1
    if idx < 0 or idx >= len(levels):
        raise HTTPException(status_code=400, detail="Invalid approval level state.")

    lvl = dict(levels[idx])
    if str(lvl.get("approver_id") or "") != user.id:
        raise HTTPException(status_code=403, detail="You are not the assigned approver for the current level.")

    now = _now()
    cleaned_comment = (comment or "").strip()[:500]
    lvl["status"] = "approved" if decision == "approve" else "rejected"
    lvl["acted_at"] = now
    lvl["comment"] = cleaned_comment
    levels[idx] = lvl

    file_oid = _parse_oid(str(doc.get("file_id") or ""), "file id")
    approval_type = str(doc.get("approval_type") or "ai_extraction")
    extraction_file_id: str | None = None

    updated_fields: list[dict[str, Any]] | None = None
    if approval_type == "ai_extraction" and fields:
        existing_by_name = {
            str(f.get("name") or ""): f for f in (doc.get("fields") or []) if isinstance(f, dict)
        }
        updated_fields = []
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

    if decision == "reject":
        approvals_collection().update_one(
            {"_id": oid},
            {"$set": {"levels": levels, "status": "rejected", "updated_at": now}},
        )
        if approval_type == "folder_upload":
            dms_files_collection().update_one(
                {"_id": file_oid},
                {"$set": {"upload_status": "rejected", "updated_at": now}},
            )
        else:
            dms_files_collection().update_one(
                {"_id": file_oid},
                {
                    "$set": {
                        "ai_extraction.saved": False,
                        "ai_extraction.approval_status": "rejected",
                        "ai_extraction.rejection_reason": cleaned_comment,
                        "ai_extraction.updated_at": now,
                    }
                },
            )
    else:
        if current_level < len(levels):
            approval_set: dict[str, Any] = {
                "levels": levels,
                "current_level": current_level + 1,
                "updated_at": now,
            }
            if updated_fields is not None:
                approval_set["fields"] = updated_fields
            approvals_collection().update_one({"_id": oid}, {"$set": approval_set})
            if approval_type == "ai_extraction" and updated_fields is not None:
                dms_files_collection().update_one(
                    {"_id": file_oid},
                    {"$set": {"ai_extraction.fields": updated_fields, "ai_extraction.updated_at": now}},
                )
        else:
            approval_set = {"levels": levels, "status": "approved", "updated_at": now}
            if updated_fields is not None:
                approval_set["fields"] = updated_fields
            approvals_collection().update_one({"_id": oid}, {"$set": approval_set})
            if approval_type == "folder_upload":
                file_doc = dms_files_collection().find_one({"_id": file_oid})
                folder_id = str((file_doc or {}).get("folder_id") or doc.get("folder_id") or "")
                folder_doc = (
                    dms_folders_collection().find_one({"_id": ObjectId(folder_id)})
                    if folder_id
                    else None
                )
                updates: dict[str, Any] = {"upload_status": "approved", "updated_at": now}
                if folder_doc and ((folder_doc.get("ai_config") or {}).get("fields")):
                    updates["ai_extraction"] = {
                        "status": "pending",
                        "version": str((file_doc or {}).get("version") or "1.0"),
                        "updated_at": now,
                    }
                    extraction_file_id = str(file_oid)
                dms_files_collection().update_one({"_id": file_oid}, {"$set": updates})
            else:
                file_set: dict[str, Any] = {
                    "ai_extraction.saved": True,
                    "ai_extraction.approval_status": "approved",
                    "ai_extraction.saved_at": now,
                    "ai_extraction.saved_by": user.id,
                    "ai_extraction.saved_by_name": user.name or user.email,
                    "ai_extraction.updated_at": now,
                }
                if updated_fields is not None:
                    file_set["ai_extraction.fields"] = updated_fields
                dms_files_collection().update_one({"_id": file_oid}, {"$set": file_set})

    updated = approvals_collection().find_one({"_id": oid}) or doc
    return serialize_approval(updated, user), extraction_file_id
