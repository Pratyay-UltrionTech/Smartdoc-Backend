"""Unit tests for batch upload validation helpers."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from app.services.batch_upload_service import (
    ALLOWED_EXTENSIONS,
    DOCUMENT_TYPES,
    MAX_FILE_BYTES,
    _safe_content_type,
    _validate_upload_item,
)


def test_validate_rejects_missing_extension() -> None:
    with pytest.raises(HTTPException) as exc:
        _validate_upload_item(
            {"filename": "noext", "data": b"abc", "content_type": "text/plain"},
            None,
            "Generic",
        )
    assert exc.value.status_code == 400
    assert "Unsupported file type" in str(exc.value.detail)


def test_validate_rejects_disallowed_extension() -> None:
    with pytest.raises(HTTPException) as exc:
        _validate_upload_item(
            {"filename": "malware.exe", "data": b"abc", "content_type": "application/octet-stream"},
            None,
            "Generic",
        )
    assert exc.value.status_code == 400


def test_validate_rejects_empty_file() -> None:
    with pytest.raises(HTTPException) as exc:
        _validate_upload_item(
            {"filename": "doc.pdf", "data": b"", "content_type": "application/pdf"},
            None,
            "Insurance",
        )
    assert exc.value.status_code == 400
    assert "empty" in str(exc.value.detail).lower()


def test_validate_rejects_oversized_file() -> None:
    with pytest.raises(HTTPException) as exc:
        _validate_upload_item(
            {
                "filename": "big.pdf",
                "data": b"x" * (MAX_FILE_BYTES + 1),
                "content_type": "application/pdf",
            },
            None,
            "Insurance",
        )
    assert exc.value.status_code == 400
    assert "40 MB" in str(exc.value.detail)


def test_validate_rejects_invalid_document_type_override() -> None:
    with pytest.raises(HTTPException) as exc:
        _validate_upload_item(
            {"filename": "a.pdf", "data": b"abc", "content_type": "application/pdf"},
            "NotAType",
            "Insurance",
        )
    assert exc.value.status_code == 400


def test_validate_accepts_allowed_pdf_and_inherits_job_type() -> None:
    result = _validate_upload_item(
        {"filename": "policy.pdf", "data": b"%PDF", "content_type": "application/octet-stream"},
        None,
        "Insurance",
    )
    assert result["filename"] == "policy.pdf"
    assert result["document_type"] == "Insurance"
    assert result["content_type"] == "application/pdf"
    assert result["size_bytes"] == 4


def test_validate_uses_explicit_document_type() -> None:
    result = _validate_upload_item(
        {"filename": "a.pdf", "data": b"abc", "content_type": "application/pdf"},
        "Bank Statement",
        "Insurance",
    )
    assert result["document_type"] == "Bank Statement"


def test_safe_content_type_defaults() -> None:
    assert _safe_content_type("x.pdf", None) == "application/pdf"
    assert _safe_content_type("x.png", "") == "image/png"
    assert _safe_content_type("x.txt", "text/plain") == "text/plain"


def test_constants_align_with_product_rules() -> None:
    assert ".pdf" in ALLOWED_EXTENSIONS
    assert "Insurance" in DOCUMENT_TYPES
    assert MAX_FILE_BYTES == 40 * 1024 * 1024
