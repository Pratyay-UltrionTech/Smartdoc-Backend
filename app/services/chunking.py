from app.config import Settings


def chunk_text(text: str, settings: Settings) -> list[dict[str, str | int]]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    size = settings.chunk_size
    overlap = settings.chunk_overlap
    chunks: list[dict[str, str | int]] = []
    start = 0
    index = 0

    while start < len(cleaned):
        end = min(start + size, len(cleaned))
        if end < len(cleaned):
            # Prefer breaking on sentence/word boundaries
            window = cleaned[start:end]
            boundary = max(window.rfind(". "), window.rfind(" "))
            if boundary > size * 0.4:
                end = start + boundary + 1

        content = cleaned[start:end].strip()
        if content:
            chunks.append({"chunk_id": index, "content": content})
            index += 1

        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)

    return chunks
