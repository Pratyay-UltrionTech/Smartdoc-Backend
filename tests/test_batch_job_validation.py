"""Unit tests for batch job field validation."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from app.services.batch_service import DOCUMENT_TYPES, FREQUENCIES, _validate_job_fields


def test_validate_job_fields_ok() -> None:
    name, doc_type, freq, time = _validate_job_fields(
        name="  Daily Insurance  ",
        document_type="Insurance",
        frequency="Daily",
        time="19:00",
    )
    assert name == "Daily Insurance"
    assert doc_type == "Insurance"
    assert freq == "daily"
    assert time == "19:00"


def test_validate_job_fields_rejects_blank_name() -> None:
    with pytest.raises(HTTPException) as exc:
        _validate_job_fields(name="   ", document_type="Insurance", frequency="daily", time="09:00")
    assert exc.value.status_code == 400


def test_validate_job_fields_rejects_bad_type() -> None:
    with pytest.raises(HTTPException):
        _validate_job_fields(name="Job", document_type="Unknown", frequency="daily", time="09:00")


def test_validate_job_fields_rejects_bad_time() -> None:
    with pytest.raises(HTTPException):
        _validate_job_fields(name="Job", document_type="Generic", frequency="weekly", time="25:99")


def test_document_types_and_frequencies_stable() -> None:
    assert DOCUMENT_TYPES == frozenset({"Insurance", "Bank Statement", "Audit Report", "Generic"})
    assert FREQUENCIES == frozenset({"daily", "weekly", "monthly"})
