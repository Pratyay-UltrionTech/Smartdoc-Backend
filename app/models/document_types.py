"""Document type and extraction status enums for Universal Document Intelligence."""

from __future__ import annotations

from enum import Enum


class DocumentType(str, Enum):
    """Supported document categories for universal extraction."""

    INSURANCE = "INSURANCE"
    BANK_STATEMENT = "BANK_STATEMENT"
    BANK_PASSBOOK = "BANK_PASSBOOK"
    AUDIT_REPORT = "AUDIT_REPORT"
    PAYMENT_VOUCHER = "PAYMENT_VOUCHER"
    TRANSACTION_REPORT = "TRANSACTION_REPORT"
    HANDWRITTEN = "HANDWRITTEN"
    GENERIC_DOCUMENT = "GENERIC_DOCUMENT"


class ExtractionStatus(str, Enum):
    """Lifecycle status for a universal extraction record."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
