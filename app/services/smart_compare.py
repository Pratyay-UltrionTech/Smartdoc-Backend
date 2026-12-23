"""Smart Compare: fuzzy paragraph → line → word HTML diff (local, no Azure)."""

from __future__ import annotations

import html
import re

import fitz
from dateutil import parser as date_parser
from diff_match_patch import diff_match_patch
from rapidfuzz import fuzz

PARA_MATCH_THRESHOLD = 80
LINE_MATCH_THRESHOLD = 85
MIN_PARTIAL_THRESHOLD = 60

DATE_PATTERN = re.compile(
    r"\b("
    r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
    r"|"
    r"\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4}"
    r"|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{2,4}"
    r")\b",
    re.IGNORECASE,
)
NUMBER_PATTERN = re.compile(r"\b\d+(?:[.,]\d+)?\b")


def normalize_whitespace(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_dates(text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        try:
            parsed = date_parser.parse(raw, dayfirst=True, fuzzy=False)
            return parsed.strftime("%d-%m-%Y")
        except (ValueError, OverflowError, TypeError):
            return raw

    return DATE_PATTERN.sub(_replace, text)


def extract_paragraphs_from_pdf_bytes(data: bytes) -> list[str]:
    paragraphs: list[str] = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            text = normalize_whitespace(page.get_text("text"))
            if not text:
                continue

            # Split on blank lines OR newline followed by a capital letter
            parts = re.split(r"\n\s*\n|(?<=\n)(?=[A-Z])", text)
            for part in parts:
                cleaned = normalize_dates(normalize_whitespace(part.replace("\n", " ")))
                if cleaned:
                    paragraphs.append(cleaned)
    return paragraphs


def numbers_changed(a: str, b: str) -> bool:
    return NUMBER_PATTERN.findall(a) != NUMBER_PATTERN.findall(b)


def dates_changed(a: str, b: str) -> bool:
    return DATE_PATTERN.findall(a) != DATE_PATTERN.findall(b)


def word_level_diff_html(a: str, b: str) -> str:
    if numbers_changed(a, b) or dates_changed(a, b):
        return (
            f'<span class="removed">{html.escape(a)}</span>'
            f'<span class="new">{html.escape(b)}</span>'
        )

    dmp = diff_match_patch()
    diffs = dmp.diff_main(a, b)
    dmp.diff_cleanupSemantic(diffs)

    parts: list[str] = []
    for op, text in diffs:
        escaped = html.escape(text)
        if op == 0:
            parts.append(f'<span class="same">{escaped}</span>')
        elif op == -1:
            parts.append(f'<span class="removed">{escaped}</span>')
        else:
            parts.append(f'<span class="new">{escaped}</span>')
    return "".join(parts)


def _best_match(
    needle: str,
    candidates: list[str],
    used: set[int],
    *,
    partial: bool = False,
) -> tuple[int, float]:
    best_idx = -1
    best_score = -1.0
    for index, candidate in enumerate(candidates):
        if index in used:
            continue
        score = (
            float(fuzz.partial_ratio(needle, candidate))
            if partial
            else float(fuzz.ratio(needle, candidate))
        )
        if score > best_score:
            best_score = score
            best_idx = index
    return best_idx, best_score


def _line_level_html(p1: str, p2: str) -> str:
    lines1 = [line.strip() for line in re.split(r"(?<=[.!?])\s+|\n+", p1) if line.strip()]
    lines2 = [line.strip() for line in re.split(r"(?<=[.!?])\s+|\n+", p2) if line.strip()]
    if not lines1:
        lines1 = [p1]
    if not lines2:
        lines2 = [p2]

    used: set[int] = set()
    blocks: list[str] = []

    for line in lines1:
        idx, score = _best_match(line, lines2, used)
        if idx >= 0 and score >= LINE_MATCH_THRESHOLD:
            used.add(idx)
            blocks.append(
                f'<div class="line same">{word_level_diff_html(line, lines2[idx])}</div>'
            )
        elif idx >= 0 and score >= MIN_PARTIAL_THRESHOLD:
            used.add(idx)
            blocks.append(
                f'<div class="line partial">{word_level_diff_html(line, lines2[idx])}</div>'
            )
        else:
            blocks.append(
                f'<div class="line removed"><span class="removed">{html.escape(line)}</span></div>'
            )

    for index, line in enumerate(lines2):
        if index not in used:
            blocks.append(
                f'<div class="line new"><span class="new">{html.escape(line)}</span></div>'
            )

    return "".join(blocks)


def compare_pdfs(pdf1: bytes, pdf2: bytes) -> str:
    paras1 = extract_paragraphs_from_pdf_bytes(pdf1)
    paras2 = extract_paragraphs_from_pdf_bytes(pdf2)

    used: set[int] = set()
    blocks: list[str] = ['<div class="compare-output">']

    for p1 in paras1:
        idx, score = _best_match(p1, paras2, used)
        if idx >= 0 and score >= PARA_MATCH_THRESHOLD:
            used.add(idx)
            blocks.append(
                f'<div class="para same">{word_level_diff_html(p1, paras2[idx])}</div>'
            )
            continue

        partial_idx, partial_score = _best_match(p1, paras2, used, partial=True)
        if partial_idx < 0 or partial_score < MIN_PARTIAL_THRESHOLD:
            blocks.append(
                f'<div class="para removed"><span class="removed">{html.escape(p1)}</span></div>'
            )
            continue

        used.add(partial_idx)
        blocks.append(
            f'<div class="para partial">{_line_level_html(p1, paras2[partial_idx])}</div>'
        )

    for index, p2 in enumerate(paras2):
        if index not in used:
            blocks.append(
                f'<div class="para new"><span class="new">{html.escape(p2)}</span></div>'
            )

    blocks.append("</div>")
    return "".join(blocks)
