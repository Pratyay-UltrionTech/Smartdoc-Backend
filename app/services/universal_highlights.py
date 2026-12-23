"""Derive dynamic key-information highlight cards from structured_data."""

from __future__ import annotations

from typing import Any

from app.models.document_types import DocumentType


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return f"{value:,.2f}"
    if isinstance(value, (int, bool)):
        return str(value)
    if isinstance(value, list):
        return str(len(value))
    if isinstance(value, dict):
        return ", ".join(f"{k}: {v}" for k, v in list(value.items())[:3])
    return str(value).strip()


def _pick(data: dict[str, Any], *keys: str) -> Any:
    lower_map = {str(k).lower(): v for k, v in data.items()}
    for key in keys:
        if key in data and data[key] not in (None, ""):
            return data[key]
        if key.lower() in lower_map and lower_map[key.lower()] not in (None, ""):
            return lower_map[key.lower()]
    return None


def _sum_transaction_field(rows: list[Any], field: str) -> float | None:
    total = 0.0
    found = False
    for row in rows:
        if not isinstance(row, dict):
            continue
        value = row.get(field)
        if value is None:
            # fuzzy key
            for key, candidate in row.items():
                if str(key).lower() == field.lower():
                    value = candidate
                    break
        if value is None or value == "":
            continue
        try:
            total += float(str(value).replace(",", "").replace("INR", "").strip())
            found = True
        except (TypeError, ValueError):
            continue
    return round(total, 2) if found else None


def build_key_highlights(
    *,
    document_type: DocumentType | None,
    structured_data: dict[str, Any] | None,
) -> list[dict[str, str]]:
    """Return dynamic highlight cards ``[{label, value}]``."""
    data = structured_data or {}
    if not data:
        return []

    highlights: list[dict[str, str]] = []
    dtype = document_type

    def add(label: str, value: Any) -> None:
        text = _fmt(value)
        if not text:
            return
        if any(item["label"].lower() == label.lower() for item in highlights):
            return
        highlights.append({"label": label, "value": text})

    transactions = _pick(data, "transactions", "entries", "line_items")
    if isinstance(transactions, list) and (
        dtype
        in {
            DocumentType.BANK_STATEMENT,
            DocumentType.BANK_PASSBOOK,
            DocumentType.TRANSACTION_REPORT,
            None,
        }
        or "account" in " ".join(data.keys()).lower()
    ):
        add("Account Number", _pick(data, "account_number", "account_no", "a/c_number"))
        add("Account Holder", _pick(data, "account_holder", "customer_name", "name"))
        add("Bank Name", _pick(data, "bank_name", "bank"))
        add("Total Transactions", len(transactions))
        debit = _sum_transaction_field(transactions, "debit")
        credit = _sum_transaction_field(transactions, "credit")
        if debit is not None:
            add("Total Debit", debit)
        if credit is not None:
            add("Total Credit", credit)

    if dtype == DocumentType.PAYMENT_VOUCHER or any(
        key in data for key in ("voucher_number", "recipient", "payee")
    ):
        add("Voucher Number", _pick(data, "voucher_number", "voucher_no", "voucher_id"))
        add("Amount", _pick(data, "amount", "total_amount", "paid_amount"))
        add("Recipient", _pick(data, "recipient", "payee", "paid_to"))
        add("Date", _pick(data, "date", "voucher_date", "payment_date"))

    if dtype == DocumentType.AUDIT_REPORT or any(
        key in data for key in ("auditor", "findings", "opinion")
    ):
        add("Company", _pick(data, "company", "client", "entity", "auditee"))
        add("Auditor", _pick(data, "auditor", "audit_firm", "firm"))
        findings = _pick(data, "findings", "key_findings")
        if isinstance(findings, list):
            add("Findings Count", len(findings))
        add("Opinion", _pick(data, "opinion", "audit_opinion"))

    if dtype == DocumentType.INSURANCE:
        add("Policy Number", _pick(data, "policy_number", "policy_no"))
        add("Policyholder", _pick(data, "policyholder_name", "insured", "account_holder"))
        add("Provider", _pick(data, "provider_name", "insurer", "provider"))
        add("Premium", _pick(data, "premium_amount", "premium"))

    # Fill with remaining important scalars.
    preferred = [
        ("Date", ("date", "issue_date", "statement_date", "document_date")),
        ("Amount", ("amount", "total", "grand_total", "balance")),
        ("Reference", ("reference", "reference_number", "ref_no", "invoice_number")),
        ("Name", ("name", "customer_name", "full_name")),
        ("Organization", ("organization", "company", "org")),
    ]
    for label, keys in preferred:
        if len(highlights) >= 6:
            break
        add(label, _pick(data, *keys))

    if len(highlights) < 4:
        for key, value in data.items():
            if len(highlights) >= 6:
                break
            if isinstance(value, (dict, list)):
                continue
            add(str(key).replace("_", " ").title(), value)

    return highlights[:8]
