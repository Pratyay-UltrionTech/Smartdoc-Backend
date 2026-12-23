"""Locate extracted field values inside OCR word polygons for PDF highlighting."""

from __future__ import annotations

import re
from typing import Any


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _polygon_to_rect(
    polygon: list[float],
    page_width: float,
    page_height: float,
) -> dict[str, float] | None:
    if len(polygon) < 8 or page_width <= 0 or page_height <= 0:
        return None

    xs = polygon[0::2]
    ys = polygon[1::2]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    return {
        "x": max(0.0, min_x / page_width),
        "y": max(0.0, min_y / page_height),
        "w": max(0.0, (max_x - min_x) / page_width),
        "h": max(0.0, (max_y - min_y) / page_height),
    }


def _merge_rects(rects: list[dict[str, float]]) -> list[dict[str, float]]:
    if not rects:
        return []

    # Merge nearby rects on the same visual line into fewer highlight boxes
    sorted_rects = sorted(rects, key=lambda r: (round(r["y"], 3), r["x"]))
    merged: list[dict[str, float]] = []

    for rect in sorted_rects:
        if not merged:
            merged.append(dict(rect))
            continue

        prev = merged[-1]
        same_line = abs(prev["y"] - rect["y"]) < 0.012
        close = rect["x"] <= prev["x"] + prev["w"] + 0.02
        if same_line and close:
            right = max(prev["x"] + prev["w"], rect["x"] + rect["w"])
            bottom = max(prev["y"] + prev["h"], rect["y"] + rect["h"])
            prev["x"] = min(prev["x"], rect["x"])
            prev["y"] = min(prev["y"], rect["y"])
            prev["w"] = right - prev["x"]
            prev["h"] = bottom - prev["y"]
        else:
            merged.append(dict(rect))

    return merged


def _find_on_page(
    page: dict[str, Any],
    needle: str,
) -> list[dict[str, float]]:
    words: list[dict[str, Any]] = page.get("words") or []
    if not words or not needle:
        return []

    normalized_needle = _normalize(needle)
    if len(normalized_needle) < 2:
        return []

    # Build a searchable string with word index mapping
    parts: list[str] = []
    spans: list[tuple[int, int, int]] = []  # start, end, word_index
    cursor = 0
    for index, word in enumerate(words):
        token = _normalize(str(word.get("content") or ""))
        if not token:
            continue
        if parts:
            parts.append(" ")
            cursor += 1
        start = cursor
        parts.append(token)
        cursor += len(token)
        spans.append((start, cursor, index))

    haystack = "".join(parts)
    match_at = haystack.find(normalized_needle)

    # Fallback: try a shortened distinctive fragment
    if match_at < 0 and len(normalized_needle) > 24:
        fragment = normalized_needle[:24]
        match_at = haystack.find(fragment)
        if match_at >= 0:
            normalized_needle = fragment

    if match_at < 0:
        # Token overlap fallback for slightly rephrased values
        needle_tokens = [t for t in normalized_needle.split(" ") if len(t) > 2]
        if len(needle_tokens) < 2:
            return []
        word_tokens = [_normalize(str(w.get("content") or "")) for w in words]
        best: tuple[int, int] | None = None
        for i in range(len(word_tokens)):
            matched = 0
            j = i
            for token in needle_tokens:
                while j < len(word_tokens) and word_tokens[j] != token:
                    j += 1
                if j >= len(word_tokens):
                    break
                matched += 1
                j += 1
            if matched >= max(2, int(len(needle_tokens) * 0.6)):
                best = (i, j - 1)
                break
        if not best:
            return []
        start_i, end_i = best
        rects = []
        for idx in range(start_i, end_i + 1):
            rect = _polygon_to_rect(
                list(words[idx].get("polygon") or []),
                float(page["width"]),
                float(page["height"]),
            )
            if rect:
                rects.append(rect)
        return _merge_rects(rects)

    match_end = match_at + len(normalized_needle)
    hit_indexes = [
        word_index
        for start, end, word_index in spans
        if end > match_at and start < match_end
    ]

    rects = []
    for idx in hit_indexes:
        rect = _polygon_to_rect(
            list(words[idx].get("polygon") or []),
            float(page["width"]),
            float(page["height"]),
        )
        if rect:
            rects.append(rect)
    return _merge_rects(rects)


def locate_fields(
    *,
    pages: list[dict[str, Any]],
    fields: dict[str, str],
    evidence: dict[str, str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    evidence = evidence or {}
    highlights: dict[str, list[dict[str, Any]]] = {}

    for key, value in fields.items():
        queries = []
        for candidate in (evidence.get(key) or "", value or ""):
            cleaned = candidate.strip()
            if cleaned and cleaned not in queries:
                queries.append(cleaned)

        page_hits: list[dict[str, Any]] = []
        for query in queries:
            for page in pages:
                rects = _find_on_page(page, query)
                if not rects:
                    continue
                page_hits.append(
                    {
                        "page": int(page["page_number"]),
                        "rects": rects,
                    }
                )
            if page_hits:
                break

        if page_hits:
            highlights[key] = page_hits

    return highlights
