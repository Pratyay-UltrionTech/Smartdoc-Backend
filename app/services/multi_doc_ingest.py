"""Multi-document ingest: page-chunk → embed → Azure multi-doc index."""

from __future__ import annotations

import re
from io import BytesIO
from uuid import uuid4

import fitz
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from docx import Document

from app.config import Settings
from app.services.blob_storage import BlobStorageService
from app.services.embeddings import EmbeddingService


def normalize_text(text: str) -> str:
    cleaned = text.replace("\x00", " ")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    # Soft-normalize "key : value" spacing
    cleaned = re.sub(r"\s*:\s*", ": ", cleaned)
    return cleaned.strip()


def extract_chunks(filename: str, data: bytes) -> list[str]:
    lower = filename.lower()

    if lower.endswith(".txt"):
        text = normalize_text(data.decode("utf-8", errors="ignore"))
        return [text] if text else []

    if lower.endswith(".docx"):
        document = Document(BytesIO(data))
        parts = [normalize_text(p.text) for p in document.paragraphs if p.text.strip()]
        joined = normalize_text("\n".join(parts))
        return [joined] if joined else []

    # Default: PDF via PyMuPDF (one chunk per page)
    chunks: list[str] = []
    with fitz.open(stream=data, filetype="pdf") as pdf:
        for page in pdf:
            text = normalize_text(page.get_text("text"))
            if text:
                chunks.append(text)
    return chunks


class MultiDocIngestService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.blob = BlobStorageService(settings)
        self.embeddings = EmbeddingService(settings)
        self.search = SearchClient(
            endpoint=settings.azure_search_endpoint,
            index_name=settings.azure_multi_doc_index,
            credential=AzureKeyCredential(settings.azure_search_api_key),
        )

    def process_blob(self, *, blob_name: str, filename: str, data: bytes | None = None) -> int:
        payload = data if data is not None else self.blob.download(blob_name)
        chunks = extract_chunks(filename, payload)
        if not chunks:
            raise ValueError(
                "No extractable text found. Scanned/image-only PDFs need OCR and are not supported here."
            )

        vectors = self.embeddings.embed_texts(chunks)
        docs = []
        for index, (content, vector) in enumerate(zip(chunks, vectors, strict=True)):
            docs.append(
                {
                    "id": f"{uuid4().hex}_{index}",
                    "content": content,
                    "embedding": vector,
                    "metadata": f"source:{blob_name}",
                    "filename": filename,
                }
            )

        # Upload in batches
        batch_size = 50
        for start in range(0, len(docs), batch_size):
            self.search.upload_documents(documents=docs[start : start + batch_size])
        return len(docs)

    def delete_by_blob(self, blob_name: str) -> int:
        filter_expr = f"metadata eq 'source:{blob_name}'"
        results = self.search.search(
            search_text="*",
            filter=filter_expr,
            select=["id"],
            top=1000,
        )
        ids = [{"id": item["id"]} for item in results if item.get("id")]
        if not ids:
            return 0

        for start in range(0, len(ids), 50):
            self.search.delete_documents(documents=ids[start : start + 50])
        return len(ids)
