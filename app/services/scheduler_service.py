"""APScheduler wiring for Batch Processing demo jobs.

Starts with FastAPI lifespan. Simulated runs only — no DI pipelines.
"""

from __future__ import annotations

import logging
from typing import Any

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from app.services import batch_service
from app.services.audit_service import MODULE_BATCH, log_audit_event

logger = logging.getLogger(__name__)

_scheduler: BackgroundScheduler | None = None


def get_scheduler() -> BackgroundScheduler | None:
    return _scheduler


def _job_id(job_id: str) -> str:
    return f"batch-job-{job_id}"


def _parse_hour_minute(time_value: str) -> tuple[int, int]:
    hour_s, minute_s = time_value.split(":")
    return int(hour_s), int(minute_s)


def _build_trigger(frequency: str, time_value: str) -> CronTrigger:
    """Build a cron trigger. Job ``time`` values are interpreted in Asia/Kolkata (IST)."""
    hour, minute = _parse_hour_minute(time_value)
    freq = (frequency or "daily").lower()
    tz = "Asia/Kolkata"
    if freq == "weekly":
        # Monday
        return CronTrigger(day_of_week="mon", hour=hour, minute=minute, timezone=tz)
    if freq == "monthly":
        return CronTrigger(day=1, hour=hour, minute=minute, timezone=tz)
    return CronTrigger(hour=hour, minute=minute, timezone=tz)


def _scheduled_execute(job_id: str) -> None:
    try:
        job = batch_service.get_job(job_id)
        if not job:
            logger.warning("Scheduled batch job missing: %s", job_id)
            return
        if not job.get("enabled"):
            logger.info("Skipping disabled batch job: %s", job_id)
            return
        run = batch_service.execute_job(
            job=job,
            triggered_by="scheduler",
            actor_email="scheduler",
        )
        log_audit_event(
            user_id=str(job.get("owner_id") or ""),
            user_email=str(job.get("created_by") or "scheduler"),
            module=MODULE_BATCH,
            action="BATCH_JOB_EXECUTED",
            document_name=str(job.get("name") or ""),
            status=str(run.get("status") or "SUCCESS"),
            details={
                "job_id": job_id,
                "triggered_by": "scheduler",
                "documents_processed": run.get("documents_processed"),
                "duration_seconds": run.get("duration_seconds"),
                "run_id": run.get("id"),
            },
        )
    except Exception:  # noqa: BLE001
        logger.exception("Scheduled batch execution failed for %s", job_id)


def schedule_job(job: dict[str, Any]) -> None:
    """Register or replace a job in the scheduler."""
    if _scheduler is None:
        return
    job_id = str(job.get("id") or "")
    if not job_id:
        return
    aps_id = _job_id(job_id)
    try:
        _scheduler.remove_job(aps_id)
    except Exception:  # noqa: BLE001
        pass

    if not job.get("enabled"):
        return

    try:
        trigger = _build_trigger(str(job.get("frequency") or "daily"), str(job.get("time") or "00:00"))
        _scheduler.add_job(
            _scheduled_execute,
            trigger=trigger,
            id=aps_id,
            args=[job_id],
            replace_existing=True,
            coalesce=True,
            max_instances=1,
            misfire_grace_time=300,
        )
        logger.info(
            "Scheduled batch job %s (%s at %s)",
            job.get("name"),
            job.get("frequency"),
            job.get("time"),
        )
    except Exception:  # noqa: BLE001
        logger.exception("Failed to schedule batch job %s", job_id)


def unschedule_job(job_id: str) -> None:
    if _scheduler is None:
        return
    try:
        _scheduler.remove_job(_job_id(job_id))
    except Exception:  # noqa: BLE001
        pass


def reload_all_jobs() -> None:
    """Load enabled jobs from Mongo and schedule them."""
    if _scheduler is None:
        return
    try:
        for job in batch_service.list_enabled_jobs():
            schedule_job(job)
    except Exception:  # noqa: BLE001
        logger.exception("Failed to reload scheduled batch jobs")


def start_scheduler() -> None:
    global _scheduler
    if _scheduler is not None:
        return
    try:
        _scheduler = BackgroundScheduler(timezone="Asia/Kolkata")
        _scheduler.start()
        reload_all_jobs()
        logger.info("Batch Processing scheduler started (timezone=Asia/Kolkata)")
    except Exception:  # noqa: BLE001
        logger.exception("Failed to start batch scheduler")
        _scheduler = None


def stop_scheduler() -> None:
    global _scheduler
    if _scheduler is None:
        return
    try:
        _scheduler.shutdown(wait=False)
    except Exception:  # noqa: BLE001
        logger.exception("Failed to stop batch scheduler")
    finally:
        _scheduler = None
