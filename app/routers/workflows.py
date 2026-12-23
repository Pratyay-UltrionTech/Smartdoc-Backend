from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.routers.auth import get_current_user
from app.services.auth import CurrentUser
from app.services.workflows import (
    create_workflow,
    delete_workflow,
    get_project_approvers,
    list_workflows,
    update_workflow,
)

router = APIRouter(prefix="/api/workspace/workflows", tags=["workflows"])


class WorkflowLevelInput(BaseModel):
    name: str = ""
    approver_id: str = ""
    approver_name: str = ""


class CreateWorkflowRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)
    workflow_type: str = Field(default="ai_extraction", pattern="^(ai_extraction|folder_upload)$")
    project_id: str = Field(..., min_length=1)
    folder_id: str = Field(..., min_length=1)
    levels: list[WorkflowLevelInput] = Field(default_factory=list)


@router.get("")
def get_workflows(user: CurrentUser = Depends(get_current_user)) -> dict[str, Any]:
    return {"items": list_workflows(user)}


@router.get("/projects/{project_id}/approvers")
def get_workflow_project_approvers(
    project_id: str,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    return {"items": get_project_approvers(project_id, user)}


@router.post("")
def post_workflow(
    payload: CreateWorkflowRequest,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    item = create_workflow(
        name=payload.name,
        description=payload.description,
        workflow_type=payload.workflow_type,
        project_id=payload.project_id,
        folder_id=payload.folder_id,
        levels=[level.model_dump() for level in payload.levels],
        user=user,
    )
    return {"ok": True, "item": item}


@router.put("/{workflow_id}")
def put_workflow(
    workflow_id: str,
    payload: CreateWorkflowRequest,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    item = update_workflow(
        workflow_id,
        name=payload.name,
        description=payload.description,
        workflow_type=payload.workflow_type,
        project_id=payload.project_id,
        folder_id=payload.folder_id,
        levels=[level.model_dump() for level in payload.levels],
        user=user,
    )
    return {"ok": True, "item": item}


@router.delete("/{workflow_id}")
def remove_workflow(
    workflow_id: str,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    delete_workflow(workflow_id, user)
    return {"ok": True, "id": workflow_id}
