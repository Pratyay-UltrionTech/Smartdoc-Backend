from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends
from pydantic import BaseModel, Field

from app.routers.auth import get_current_user
from app.services.approvals import decide_approval, get_approval, list_my_approvals
from app.services.auth import CurrentUser
from app.services.dms_ai import run_file_extraction

router = APIRouter(prefix="/api/workspace/approvals", tags=["approvals"])


class ApprovalFieldItem(BaseModel):
    name: str
    value: str = ""


class ApprovalDecisionRequest(BaseModel):
    decision: str = Field(..., pattern="^(approve|reject)$")
    comment: str = Field(default="", max_length=500)
    fields: list[ApprovalFieldItem] | None = None


@router.get("")
def get_my_approvals(user: CurrentUser = Depends(get_current_user)) -> dict[str, Any]:
    return {"items": list_my_approvals(user)}


@router.get("/{approval_id}")
def get_approval_detail(
    approval_id: str,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    return {"item": get_approval(approval_id, user)}


@router.post("/{approval_id}/decision")
def post_approval_decision(
    approval_id: str,
    payload: ApprovalDecisionRequest,
    background: BackgroundTasks,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    item, extraction_file_id = decide_approval(
        approval_id,
        decision=payload.decision,
        comment=payload.comment,
        fields=[f.model_dump() for f in payload.fields] if payload.fields is not None else None,
        user=user,
    )
    if extraction_file_id:
        background.add_task(run_file_extraction, extraction_file_id)
    return {"ok": True, "item": item}
