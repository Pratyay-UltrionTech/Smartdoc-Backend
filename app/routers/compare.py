from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.services.audit_service import MODULE_COMPARE, log_audit_event
from app.services.auth import CurrentUser, get_current_user
from app.services.side_by_side_compare import compare_pdfs_sbs
from app.services.smart_compare import compare_pdfs

router = APIRouter(tags=["document-comparison"])


async def _read_pdf(upload: UploadFile, label: str) -> bytes:
    if not upload.filename:
        raise HTTPException(status_code=400, detail=f"{label} filename is required.")
    if not upload.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail=f"{label} must be a PDF.")
    data = await upload.read()
    if not data:
        raise HTTPException(status_code=400, detail=f"{label} is empty.")
    return data


@router.post("/api/compare")
async def smart_compare(
    pdf1: UploadFile = File(...),
    pdf2: UploadFile = File(...),
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, str]:
    primary = await _read_pdf(pdf1, "Primary PDF")
    comparison = await _read_pdf(pdf2, "Comparison PDF")
    try:
        html_result = compare_pdfs(primary, comparison)
    except Exception as exc:  # noqa: BLE001
        log_audit_event(
            user_id=user.id,
            user_email=user.email,
            module=MODULE_COMPARE,
            action="COMPARE",
            document_name=f"{pdf1.filename} vs {pdf2.filename}",
            status="FAILURE",
            details={"mode": "smart", "error": str(exc)},
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    log_audit_event(
        user_id=user.id,
        user_email=user.email,
        module=MODULE_COMPARE,
        action="COMPARE",
        document_name=f"{pdf1.filename} vs {pdf2.filename}",
        status="SUCCESS",
        details={"mode": "smart"},
    )
    return {"html_result": html_result}


@router.post("/api/compare-sbs")
async def side_by_side_compare(
    file1: UploadFile = File(...),
    file2: UploadFile = File(...),
    user: CurrentUser = Depends(get_current_user),
) -> dict[str, str]:
    primary = await _read_pdf(file1, "PDF 1")
    comparison = await _read_pdf(file2, "PDF 2")
    try:
        result = compare_pdfs_sbs(primary, comparison)
    except Exception as exc:  # noqa: BLE001
        log_audit_event(
            user_id=user.id,
            user_email=user.email,
            module=MODULE_COMPARE,
            action="COMPARE",
            document_name=f"{file1.filename} vs {file2.filename}",
            status="FAILURE",
            details={"mode": "side-by-side", "error": str(exc)},
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    log_audit_event(
        user_id=user.id,
        user_email=user.email,
        module=MODULE_COMPARE,
        action="COMPARE",
        document_name=f"{file1.filename} vs {file2.filename}",
        status="SUCCESS",
        details={"mode": "side-by-side"},
    )
    return result
