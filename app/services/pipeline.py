from uuid import uuid4

from app.config import Settings
from app.services.blob_storage import BlobStorageService
from app.services.chunking import chunk_text
from app.services.embeddings import EmbeddingService
from app.services.extraction import ExtractionService
from app.services.extracted_store import build_ai_data
from app.services.locate import locate_fields
from app.services.ocr import OcrService
from app.services.search import SearchService

FIELD_QUERIES = [
    "policyholder name insured person customer name",
    "date of issue policy issue date commencement date start date",
    "expiration date maturity date end date policy term expiry",
    "provider insurer insurance company name HDFC",
    "policyholder address residential address correspondence address",
    "policy number policy no UIN identification number",
    "premium amount instalment premium sum premium payable",
    "deductible premium frequency premium paying term payment mode",
    "terms conditions exclusions free look limitations",
]


class DocumentIntelligencePipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.blob = BlobStorageService(settings)
        self.ocr = OcrService(settings)
        self.embeddings = EmbeddingService(settings)
        self.search = SearchService(settings)
        self.extraction = ExtractionService(settings)

    def process(self, *, filename: str, content_type: str, data: bytes) -> dict:
        document_id = uuid4().hex
        uploaded = self.blob.upload(filename, data, content_type)

        layout = self.ocr.analyze(data)
        text = layout["text"]
        if not text:
            raise ValueError("No text could be extracted from the document.")

        chunks = chunk_text(text, self.settings)
        if not chunks:
            raise ValueError("Document produced no searchable chunks.")

        vectors = self.embeddings.embed_texts([str(chunk["content"]) for chunk in chunks])
        dimensions = len(vectors[0])
        self.search.ensure_index(dimensions)

        search_docs = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            chunk_id = int(chunk["chunk_id"])
            search_docs.append(
                {
                    "id": f"{document_id}_{chunk_id}",
                    "content": chunk["content"],
                    "embedding": vector,
                    "metadata": document_id,
                }
            )
        self.search.upsert_chunks(search_docs)

        retrieved: list[str] = []
        for query in FIELD_QUERIES:
            query_vector = self.embeddings.embed_query(query)
            hits = self.search.vector_search(
                query_vector=query_vector,
                document_id=document_id,
                top_k=min(4, len(chunks)),
            )
            retrieved.extend(hits)

        all_chunk_text = [str(chunk["content"]) for chunk in chunks]
        if len(chunks) <= 8:
            context = list(dict.fromkeys(all_chunk_text))
        else:
            head_chunks = all_chunk_text[:2]
            context = list(dict.fromkeys(head_chunks + retrieved))

        fields, evidence, confidences = self.extraction.extract_fields(
            filename=filename,
            context_chunks=context,
        )
        highlights = locate_fields(
            pages=layout["pages"],
            fields=fields,
            evidence=evidence,
        )
        ai_data = build_ai_data(fields, confidences)
        page_count = len(layout.get("pages") or [])
        word_count = len(text.split())

        return {
            "document_id": document_id,
            "filename": filename,
            "blob_name": uploaded["blob_name"],
            "blob_url": uploaded["blob_url"],
            "chunk_count": len(chunks),
            "pageCount": page_count,
            "wordCount": word_count,
            "fields": fields,
            "field_confidences": confidences,
            "accuracy": ai_data["accuracy"],
            "ai_data": ai_data,
            "highlights": highlights,
        }
