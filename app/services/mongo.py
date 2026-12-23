from functools import lru_cache

from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database

from app.config import get_settings


@lru_cache
def get_mongo_client() -> MongoClient:
    settings = get_settings()
    if not settings.mongo_uri:
        raise RuntimeError("MONGO_URI is not configured.")
    return MongoClient(settings.mongo_uri.strip())


def get_db() -> Database:
    settings = get_settings()
    if not settings.mongo_db_name:
        raise RuntimeError("MONGO_DB_NAME is not configured.")
    return get_mongo_client()[settings.mongo_db_name.strip()]


def extracted_collection() -> Collection:
    return get_db()["extracted_data"]


def universal_extractions_collection() -> Collection:
    """MongoDB collection for Universal Document Intelligence extractions.

    Documents store dynamic ``structured_data`` (no fixed field schema).
    """
    return get_db()["universal_extractions"]


def users_collection() -> Collection:
    return get_db()["users"]


def companies_collection() -> Collection:
    """MongoDB collection for tenant companies managed by super admin."""
    return get_db()["companies"]


def multi_doc_files_collection() -> Collection:
    """Ownership map for multi-doc Q&A blobs."""
    return get_db()["multi_doc_files"]


def audit_logs_collection() -> Collection:
    """Append-only audit trail for governance / demo visibility."""
    return get_db()["audit_logs"]


def batch_jobs_collection() -> Collection:
    """Scheduled batch job definitions (demo batch processing)."""
    return get_db()["batch_jobs"]


def batch_job_runs_collection() -> Collection:
    """Batch job execution history (simulated runs)."""
    return get_db()["batch_job_runs"]


def batch_uploads_collection() -> Collection:
    """Batch multi-file upload queue with simulated extraction results."""
    return get_db()["batch_uploads"]


def dms_projects_collection() -> Collection:
    """DMS projects scoped by company."""
    return get_db()["dms_projects"]


def dms_folders_collection() -> Collection:
    """DMS folders belonging to a project."""
    return get_db()["dms_folders"]


def dms_files_collection() -> Collection:
    """DMS files uploaded into a project folder."""
    return get_db()["dms_files"]


def rbac_collection() -> Collection:
    """Per-company access control: tool, project, and workflow permissions."""
    return get_db()["rbac"]


def workflows_collection() -> Collection:
    """Per-company document approval workflows."""
    return get_db()["workflows"]


def approvals_collection() -> Collection:
    """Document AI extraction approval requests."""
    return get_db()["approvals"]


def usage_logs_collection() -> Collection:
    """Per-company Azure AI, OCR, Search, and resource usage ledger."""
    return get_db()["usage_logs"]
