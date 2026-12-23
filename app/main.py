from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.routers.analytics import router as analytics_router
from app.routers.audit import router as audit_router
from app.routers.auth import admin_router, router as auth_router
from app.routers.batch import router as batch_router
from app.routers.companies import (
    router as companies_router,
    workspace_users_router,
)
from app.routers.compare import router as compare_router
from app.routers.dms import router as dms_router
from app.routers.document_intelligence import router as document_intelligence_router
from app.routers.multi_doc import router as multi_doc_router
from app.routers.pii import router as pii_router
from app.routers.rbac import router as rbac_router
from app.routers.approvals import router as approvals_router
from app.routers.workflows import router as workflows_router
from app.routers.universal_documents import router as universal_documents_router
from app.services.audit_service import ensure_audit_indexes
from app.services.auth import ensure_admin_user
from app.services.batch_service import ensure_batch_indexes
from app.services.batch_upload_service import ensure_upload_indexes
from app.services.scheduler_service import start_scheduler, stop_scheduler


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_admin_user(get_settings())
    ensure_audit_indexes()
    ensure_batch_indexes()
    ensure_upload_indexes()
    start_scheduler()
    try:
        yield
    finally:
        stop_scheduler()


app = FastAPI(title="SmartDoc API", version="0.1.0", lifespan=lifespan)

_settings = get_settings()
_cors_origins = [origin.strip() for origin in _settings.cors_origins.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(admin_router)
app.include_router(companies_router)
app.include_router(workspace_users_router)
app.include_router(dms_router)
app.include_router(rbac_router)
app.include_router(workflows_router)
app.include_router(approvals_router)
app.include_router(document_intelligence_router)
app.include_router(multi_doc_router)
app.include_router(compare_router)
app.include_router(analytics_router)
app.include_router(universal_documents_router)
app.include_router(pii_router)
app.include_router(audit_router)
app.include_router(batch_router)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
