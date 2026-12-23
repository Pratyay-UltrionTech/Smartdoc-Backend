"""Side-by-Side Compare: per-page exact word-set diffs with PDF highlights."""

from __future__ import annotations

from io import BytesIO

import fitz


def _extract_words(doc: fitz.Document) -> dict[int, list[dict]]:
    pages: dict[int, list[dict]] = {}
    for page_index, page in enumerate(doc):
        words = []
        for item in page.get_text("words"):
            # x0, y0, x1, y1, word, block, line, word_no
            x0, y0, x1, y1, word, *_ = item
            token = (word or "").strip()
            if not token:
                continue
            words.append(
                {
                    "word": token,
                    "bbox": fitz.Rect(x0, y0, x1, y1),
                }
            )
        pages[page_index] = words
    return pages


def highlight_mismatches(doc: fitz.Document, words: list[dict], color: tuple[float, float, float]) -> None:
    for item in words:
        page_index = item["page"]
        if page_index < 0 or page_index >= doc.page_count:
            continue
        page = doc[page_index]
        annot = page.add_highlight_annot(item["bbox"])
        annot.set_colors(stroke=color)
        annot.update()


def compare_pdfs_sbs(pdf1: bytes, pdf2: bytes) -> dict[str, str]:
    doc1 = fitz.open(stream=pdf1, filetype="pdf")
    doc2 = fitz.open(stream=pdf2, filetype="pdf")

    try:
        words1 = _extract_words(doc1)
        words2 = _extract_words(doc2)
        max_pages = max(doc1.page_count, doc2.page_count)

        only_pdf1: list[dict] = []
        only_pdf2: list[dict] = []

        for page_index in range(max_pages):
            page_words1 = words1.get(page_index, [])
            page_words2 = words2.get(page_index, [])
            set1 = {item["word"] for item in page_words1}
            set2 = {item["word"] for item in page_words2}

            for item in page_words1:
                if item["word"] not in set2:
                    only_pdf1.append({"page": page_index, "bbox": item["bbox"]})

            for item in page_words2:
                if item["word"] not in set1:
                    only_pdf2.append({"page": page_index, "bbox": item["bbox"]})

        # PDF1-only → pinkish, PDF2-only → yellow
        highlight_mismatches(doc1, only_pdf1, (1, 0.6, 0.6))
        highlight_mismatches(doc2, only_pdf2, (1, 1, 0))

        # Flatten highlight appearance into page content so browser zoom/scale stays correct
        doc1.bake(annots=True, widgets=False)
        doc2.bake(annots=True, widgets=False)

        out1 = BytesIO()
        out2 = BytesIO()
        doc1.save(out1, deflate=True, garbage=3)
        doc2.save(out2, deflate=True, garbage=3)

        return {
            "pdf1": out1.getvalue().decode("latin1"),
            "pdf2": out2.getvalue().decode("latin1"),
        }
    finally:
        doc1.close()
        doc2.close()
