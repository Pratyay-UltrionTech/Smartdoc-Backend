from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.services.analytics import (
    calculate_summary,
    calculate_trends,
    list_pdf_details,
)
from app.services.auth import CurrentUser, get_current_user

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


class AnalyticsFilterRequest(BaseModel):
    filter: str = Field(default="all", pattern="^(all|day|week|month)$")


@router.post("")
def analytics_summary(
    payload: AnalyticsFilterRequest,
    user: CurrentUser = Depends(get_current_user),
) -> dict:
    try:
        return calculate_summary(
            payload.filter,
            owner_id=user.id,
            is_admin=user.is_admin,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/trends")
def analytics_trends(
    payload: AnalyticsFilterRequest,
    user: CurrentUser = Depends(get_current_user),
) -> dict:
    try:
        return calculate_trends(
            payload.filter,
            owner_id=user.id,
            is_admin=user.is_admin,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/pdf-details")
def analytics_pdf_details(
    user: CurrentUser = Depends(get_current_user),
) -> dict:
    try:
        return list_pdf_details(owner_id=user.id, is_admin=user.is_admin)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
