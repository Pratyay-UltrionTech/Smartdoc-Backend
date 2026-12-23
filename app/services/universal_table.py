"""Convert dynamic structured_data into a frontend-ready table.

No hardcoded document schemas — heuristics detect list-of-object collections
(transactions, findings, etc.) or fall back to key-value rows.
"""

from __future__ import annotations

from typing import Any


def _stringify(value: Any) -> Any:
    """Normalize cell values for JSON-safe table cells."""
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        if not value:
            return ""
        if all(isinstance(item, (str, int, float, bool)) or item is None for item in value):
            return ", ".join("" if item is None else str(item) for item in value)
        return str(value)
    if isinstance(value, dict):
        return str(value)
    return str(value)


def _is_list_of_dicts(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(item, dict) for item in value)


def _columns_from_rows(rows: list[dict[str, Any]]) -> list[str]:
    columns: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            key_str = str(key)
            if key_str not in seen:
                seen.add(key_str)
                columns.append(key_str)
    return columns


def convert_to_table(structured_data: dict[str, Any] | None) -> dict[str, Any]:
    """Build ``{columns, rows}`` from arbitrary AI-generated structured data.

    Strategy (in order):
    1. Prefer the largest list-of-dicts field (e.g. transactions, findings).
    2. If the root itself is conceptually tabular, use scalar key-value pairs.
    3. Otherwise flatten top-level scalars into Field / Value rows.
    """
    data = structured_data or {}
    if not isinstance(data, dict) or not data:
        return {"columns": [], "rows": []}

    # Prefer richest list-of-dicts collection for multi-row tables.
    list_candidates: list[tuple[str, list[dict[str, Any]]]] = []
    for key, value in data.items():
        if _is_list_of_dicts(value):
            list_candidates.append((str(key), value))  # type: ignore[arg-type]

    if list_candidates:
        list_candidates.sort(key=lambda item: len(item[1]), reverse=True)
        _field_name, records = list_candidates[0]
        columns = _columns_from_rows(records)
        rows = [[_stringify(record.get(col)) for col in columns] for record in records]
        return {"columns": columns, "rows": rows}

    # Single nested object that itself contains a list-of-dicts.
    for value in data.values():
        if isinstance(value, dict):
            nested = convert_to_table(value)
            if nested.get("columns") and nested.get("rows"):
                return nested

    # Generic key-value table for scalar / mixed top-level fields.
    columns = ["field", "value"]
    rows: list[list[Any]] = []
    for key, value in data.items():
        rows.append([str(key), _stringify(value)])
    return {"columns": columns, "rows": rows}
