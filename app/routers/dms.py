"""Document Management System (DMS) routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel, Field

from app.services.auth import CurrentUser, get_current_user
from app.services.dms import (
    clear_folder_ai_config,
    create_folder,
    create_project,
    delete_file,
    delete_folder,
    delete_project,
    get_file_for_download,
    list_files,
    list_folders,
    list_projects,
    queue_file_extraction,
    render_office_preview_html,
    save_file_extraction,
    set_folder_ai_config,
    upload_file_version,
    upload_files,
)
from app.services.dms_ai import delete_file_vectors, run_file_extraction
from app.services.dms_chat import answer_folder_question

router = APIRouter(prefix="/api/dms", tags=["dms"])


class CreateProjectRequest(BaseModel):
    name: str = Field(min_length=1)
    description: str = ""


class CreateFolderRequest(BaseModel):
    name: str = Field(min_length=1)
    parent_id: str | None = None


class AiFieldRequest(BaseModel):
    name: str
    hint: str = ""


class FolderAiConfigRequest(BaseModel):
    description: str
    fields: list[AiFieldRequest]
    reprocess_existing: bool = True


def _queue_extractions(background: BackgroundTasks, items: list[dict[str, Any]]) -> None:
    for item in items:
        if (item.get("ai_extraction") or {}).get("status") == "pending":
            background.add_task(run_file_extraction, item["id"])


def _queue_vector_cleanup(background: BackgroundTasks, file_ids: list[str]) -> None:
    for file_id in file_ids:
        background.add_task(delete_file_vectors, file_id)


@router.get("/projects")
def dms_list_projects(user: CurrentUser = Depends(get_current_user)) -> dict[str, Any]:
    return {"items": list_projects(user)}


@router.post("/projects")
def dms_create_project(
    payload: CreateProjectRequest,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    project = create_project(name=payload.name, description=payload.description, user=user)
    return {"ok": True, "project": project}


@router.delete("/projects/{project_id}")
def dms_delete_project(
    project_id: str,
    background: BackgroundTasks,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    _queue_vector_cleanup(background, delete_project(project_id, user))
    return {"ok": True, "id": project_id}


@router.get("/projects/{project_id}/folders")
def dms_list_folders(
    project_id: str,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    return {"items": list_folders(project_id, user)}


@router.post("/projects/{project_id}/folders")
def dms_create_folder(
    project_id: str,
    payload: CreateFolderRequest,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    folder = create_folder(project_id, name=payload.name, parent_id=payload.parent_id, user=user)
    return {"ok": True, "folder": folder}


@router.delete("/projects/{project_id}/folders/{folder_id}")
def dms_delete_folder(
    project_id: str,
    folder_id: str,
    background: BackgroundTasks,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    _queue_vector_cleanup(background, delete_folder(project_id, folder_id, user))
    return {"ok": True, "id": folder_id}


@router.put("/projects/{project_id}/folders/{folder_id}/ai")
def dms_set_folder_ai(
    project_id: str,
    folder_id: str,
    payload: FolderAiConfigRequest,
    background: BackgroundTasks,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    folder, queued = set_folder_ai_config(
        project_id,
        folder_id,
        description=payload.description,
        fields=[field.model_dump() for field in payload.fields],
        reprocess_existing=payload.reprocess_existing,
        user=user,
    )
    for file_id in queued:
        background.add_task(run_file_extraction, file_id)
    return {"ok": True, "folder": folder, "queued": len(queued)}


class FolderChatMessage(BaseModel):
    role: str
    content: str = Field(default="", max_length=8000)


class FolderChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    history: list[FolderChatMessage] = Field(default_factory=list)


@router.post("/projects/{project_id}/folders/{folder_id}/chat")
def dms_folder_chat(
    project_id: str,
    folder_id: str,
    payload: FolderChatRequest,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    return answer_folder_question(
        project_id,
        folder_id,
        question=payload.question,
        history=[message.model_dump() for message in payload.history],
        user=user,
    )


@router.delete("/projects/{project_id}/folders/{folder_id}/ai")
def dms_clear_folder_ai(
    project_id: str,
    folder_id: str,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    return {"ok": True, "folder": clear_folder_ai_config(project_id, folder_id, user)}


@router.get("/projects/{project_id}/files")
def dms_list_files(
    project_id: str,
    folder_id: str | None = Query(default=None),
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    return {"items": list_files(project_id, folder_id=folder_id, user=user)}


@router.post("/projects/{project_id}/upload")
async def dms_upload_files(
    project_id: str,
    background: BackgroundTasks,
    folder_id: str = Form(...),
    files: list[UploadFile] = File(...),
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    items = await upload_files(project_id, folder_id=folder_id, files=files, user=user)
    _queue_extractions(background, items)
    return {"ok": True, "items": items}


@router.post("/files/{file_id}/versions")
async def dms_upload_file_version(
    file_id: str,
    background: BackgroundTasks,
    file: UploadFile = File(...),
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    item = await upload_file_version(file_id, file=file, user=user)
    _queue_extractions(background, [item])
    return {"ok": True, "item": item}


@router.post("/files/{file_id}/extract")
def dms_extract_file(
    file_id: str,
    background: BackgroundTasks,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    item = queue_file_extraction(file_id, user)
    background.add_task(run_file_extraction, file_id)
    return {"ok": True, "item": item}


class SaveAiFieldItem(BaseModel):
    name: str
    value: str = ""


class SaveAiDataRequest(BaseModel):
    fields: list[SaveAiFieldItem] = Field(default_factory=list)


@router.put("/files/{file_id}/ai-data")
def dms_save_file_ai_data(
    file_id: str,
    payload: SaveAiDataRequest,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    item = save_file_extraction(
        file_id,
        fields=[field.model_dump() for field in payload.fields],
        user=user,
    )
    return {"ok": True, "item": item}


@router.get("/files/{file_id}/view")
def dms_view_file(
    file_id: str,
    version: str | None = Query(default=None),
    user: CurrentUser = Depends(get_current_user),
) -> Response:
    path, filename, content_type = get_file_for_download(file_id, user, version=version)
    preview_html = render_office_preview_html(path, filename)
    if preview_html is not None:
        return HTMLResponse(content=preview_html, media_type="text/html; charset=utf-8")
    return FileResponse(
        path=path,
        filename=filename,
        media_type=content_type,
        content_disposition_type="inline",
    )


@router.get("/files/{file_id}/download")
def dms_download_file(
    file_id: str,
    version: str | None = Query(default=None),
    user: CurrentUser = Depends(get_current_user),
) -> FileResponse:
    path, filename, content_type = get_file_for_download(file_id, user, version=version)
    return FileResponse(path=path, filename=filename, media_type=content_type)


@router.delete("/files/{file_id}")
def dms_delete_file(
    file_id: str,
    background: BackgroundTasks,
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    delete_file(file_id, user)
    background.add_task(delete_file_vectors, file_id)
    return {"ok": True, "id": file_id}
