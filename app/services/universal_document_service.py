"""Universal Document Intelligence service.

Orchestrates upload → text extraction → type detection → dynamic AI extraction
→ table generation → MongoDB persistence. Does not touch insurance Document
Intelligence, multi-doc Q&A, or compare pipelines.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any

from bson import ObjectId
from fastapi import HTTPException, UploadFile

from app.config import Settings, get_settings
from app.models.document_types import DocumentType, ExtractionStatus
from app.schemas.universal_documents import (
    DetectedEntity,
    DocumentQuality,
    DocumentTypeResponse,
    DocumentUploadResponse,
    KeyHighlight,
    ScriptDetection,
    TableData,
    UniversalExtractionListResponse,
    UniversalExtractionResponse,
)
from app.services.auth import CurrentUser, assert_owner_or_admin, owner_query
from app.services.blob_storage import BlobStorageService
from app.services.mongo import universal_extractions_collection
from app.services.universal_ai_extractor import (
    UniversalAIExtractor,
    compute_overall_confidence,
)
from app.services.universal_highlights import build_key_highlights
from app.services.universal_quality import analyze_document_quality
from app.services.universal_table import convert_to_table
from app.services.universal_text_extractor import UniversalTextExtractor

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf",
        ".png",
        ".jpg",
        ".jpeg",
        ".docx",
        ".txt",
        ".csv",
        ".xlsx",
    }
)

EXTENSION_CONTENT_TYPES: dict[str, str] = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".csv": "text/csv",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _sanitize_filename(filename: str) -> str:
    safe = filename.replace("\\", "/").split("/")[-1]
    return "".join(ch if ch.isalnum() or ch in "._- " else "_" for ch in safe).strip() or "document"


def _normalize_extension(filename: str) -> str:
    return PurePosixPath(filename.replace("\\", "/")).suffix.lower()


def validate_supported_file(filename: str | None) -> str:
    """Validate that *filename* has a supported extension."""
    if not filename or not filename.strip():
        raise HTTPException(status_code=400, detail="A file name is required.")

    extension = _normalize_extension(filename)
    if extension not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported file type '{extension or '(none)'}'. Allowed: {allowed}",
        )
    return extension


def _serialize_record(doc: dict[str, Any], *, lean: bool = False) -> UniversalExtractionResponse:
    """Convert a MongoDB document into an API response model."""
    raw_id = doc.get("_id")
    record_id = str(raw_id) if raw_id is not None else doc.get("id", "")

    document_type = doc.get("document_type")
    if isinstance(document_type, str):
        try:
            document_type = DocumentType(document_type)
        except ValueError:
            document_type = DocumentType.GENERIC_DOCUMENT

    status = doc.get("status", ExtractionStatus.PENDING.value)
    if isinstance(status, str):
        try:
            status = ExtractionStatus(status)
        except ValueError:
            status = ExtractionStatus.PENDING

    table_raw = doc.get("table_data") or {}
    table_data = TableData(
        columns=list(table_raw.get("columns") or []),
        rows=[] if lean else list(table_raw.get("rows") or []),
    )

    quality_raw = doc.get("quality")
    quality = DocumentQuality(**quality_raw) if isinstance(quality_raw, dict) else None

    script_raw = doc.get("script")
    script = ScriptDetection(**script_raw) if isinstance(script_raw, dict) else None

    entities: list[DetectedEntity] = []
    if not lean:
        for item in doc.get("entities") or []:
            if isinstance(item, dict) and item.get("text"):
                entities.append(DetectedEntity(**item))

    highlights: list[KeyHighlight] = []
    if not lean:
        for item in doc.get("key_highlights") or []:
            if isinstance(item, dict) and item.get("label") is not None:
                highlights.append(
                    KeyHighlight(
                        label=str(item.get("label") or ""),
                        value=str(item.get("value") or ""),
                    )
                )

    return UniversalExtractionResponse(
        id=record_id,
        document_name=str(doc.get("document_name") or ""),
        document_type=document_type,
        blob_url=None if lean else doc.get("blob_url"),
        status=status,
        confidence=doc.get("confidence"),
        reasoning=None if lean else (doc.get("classification_reasoning") or doc.get("reasoning")),
        structured_data={} if lean else dict(doc.get("structured_data") or {}),
        table_data=table_data,
        raw_text=None if lean else doc.get("raw_text"),
        cleaned_text=None if lean else doc.get("cleaned_text"),
        quality=quality,
        script=script,
        entities=entities,
        key_highlights=highlights,
        page_count=int(doc.get("page_count") or 0),
        word_count=int(doc.get("word_count") or 0),
        created_at=doc.get("created_at"),
        updated_at=doc.get("updated_at"),
    )


class UniversalDocumentService:
    """End-to-end Universal Document Intelligence pipeline."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.text_extractor = UniversalTextExtractor(self.settings)
        self.ai_extractor = UniversalAIExtractor(self.settings)
        self.blob = BlobStorageService(self.settings)

    async def upload_document(
        self,
        file: UploadFile,
        document_type: DocumentType | None = None,
        user: CurrentUser | None = None,
    ) -> DocumentUploadResponse:
        """Full pipeline: store blob, extract text, classify, extract, save."""
        if user is None:
            raise HTTPException(status_code=401, detail="Authentication required.")
        extension = validate_supported_file(file.filename)
        document_name = _sanitize_filename(file.filename or "document")
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        content_type = (
            file.content_type
            or EXTENSION_CONTENT_TYPES.get(extension)
            or "application/octet-stream"
        )
        record_id = str(ObjectId())
        now = _now()
        owner_id = user.id

        # Persist a processing placeholder early so clients can poll by id.
        try:
            universal_extractions_collection().insert_one(
                {
                    "_id": ObjectId(record_id),
                    "document_name": document_name,
                    "document_type": document_type.value if document_type else None,
                    "blob_url": None,
                    "status": ExtractionStatus.PROCESSING.value,
                    "confidence": None,
                    "structured_data": {},
                    "table_data": {"columns": [], "rows": []},
                    "raw_text": None,
                    "page_count": 0,
                    "word_count": 0,
                    "content_type": content_type,
                    "file_extension": extension,
                    "size_bytes": len(data),
                    "owner_id": owner_id,
                    "created_at": now,
                    "updated_at": now,
                }
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=503,
                detail=f"Unable to store document metadata: {exc}",
            ) from exc

        blob_url: str | None = None
        blob_name: str | None = None
        try:
            uploaded = await asyncio.to_thread(
                self.blob.upload,
                document_name,
                data,
                content_type,
            )
            blob_url = uploaded.get("blob_url")
            blob_name = uploaded.get("blob_name")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Blob upload failed for %s: %s", document_name, exc)

        try:
            pipeline_started = time.perf_counter()

            ocr_started = time.perf_counter()
            text_result = await asyncio.to_thread(
                self.extract_raw_text,
                record_id,
                data,
                document_name,
                extension,
            )
            ocr_ms = (time.perf_counter() - ocr_started) * 1000.0
            raw_text = str(text_result.get("raw_text") or "")
            page_count = int(text_result.get("page_count") or 0)
            word_count = int(text_result.get("word_count") or 0)
            ocr_confidence = float(text_result.get("ocr_confidence") or 0.0)

            if not raw_text.strip():
                raise ValueError("No text could be extracted from the document.")

            quality_dict = await asyncio.to_thread(
                analyze_document_quality,
                data=data,
                extension=extension,
                ocr_confidence=ocr_confidence,
                raw_text=raw_text,
            )

            ai_started = time.perf_counter()
            enrichment = await asyncio.to_thread(
                self.ai_extractor.enrich_ocr_intelligence,
                filename=document_name,
                raw_text=raw_text,
            )
            cleaned_text = str(enrichment.get("cleaned_text") or raw_text)
            script_type = str(enrichment.get("script_type") or "PRINTED")
            script_confidence = float(enrichment.get("script_confidence") or 0.0)
            entities = list(enrichment.get("entities") or [])

            # Prefer AI script signal for handwriting flag on the quality card.
            quality_dict["handwriting_detected"] = script_type in {"HANDWRITTEN", "MIXED"}
            quality = DocumentQuality(**quality_dict)
            script = ScriptDetection(script_type=script_type, confidence=script_confidence)  # type: ignore[arg-type]

            text_for_extraction = cleaned_text or raw_text

            if document_type is None:
                detected = await asyncio.to_thread(
                    self._detect_document_type_internal,
                    document_name,
                    text_for_extraction,
                )
                document_type = detected["document_type"]
                classification_confidence = float(detected["confidence"])
                reasoning = detected.get("reasoning")
            else:
                classification_confidence = 100.0
                reasoning = "Document type supplied by client."

            # If handwriting dominates and type is generic, prefer HANDWRITTEN.
            if (
                script_type == "HANDWRITTEN"
                and document_type == DocumentType.GENERIC_DOCUMENT
                and script_confidence >= 70
            ):
                document_type = DocumentType.HANDWRITTEN

            extraction = await asyncio.to_thread(
                self.extract_structured_data,
                filename=document_name,
                raw_text=text_for_extraction,
                document_type=document_type,
            )
            ai_ms = (time.perf_counter() - ai_started) * 1000.0
            structured_data = dict(extraction.get("structured_data") or {})
            extraction_confidence = float(extraction.get("confidence") or 0.0)

            table_data = convert_to_table(structured_data)
            key_highlights = build_key_highlights(
                document_type=document_type,
                structured_data=structured_data,
            )
            overall_confidence = compute_overall_confidence(
                ocr_confidence=ocr_confidence,
                classification_confidence=classification_confidence,
                extraction_confidence=extraction_confidence,
            )
            total_ms = (time.perf_counter() - pipeline_started) * 1000.0
            processing_metrics = {
                "ocr_ms": round(ocr_ms, 2),
                "ai_ms": round(ai_ms, 2),
                "total_ms": round(total_ms, 2),
            }

            saved = self.save_extraction(
                extraction_id=record_id,
                document_name=document_name,
                document_type=document_type,
                blob_url=blob_url,
                status=ExtractionStatus.COMPLETED,
                confidence=overall_confidence,
                structured_data=structured_data,
                table_data=table_data,
                raw_text=raw_text,
                page_count=page_count,
                word_count=word_count,
                owner_id=owner_id,
                extra_fields={
                    "blob_name": blob_name,
                    "content_type": content_type,
                    "file_extension": extension,
                    "size_bytes": len(data),
                    "ocr_confidence": ocr_confidence,
                    "classification_confidence": classification_confidence,
                    "extraction_confidence": extraction_confidence,
                    "classification_reasoning": reasoning,
                    "cleaned_text": cleaned_text,
                    "quality": quality.model_dump(),
                    "script": script.model_dump(),
                    "entities": entities,
                    "key_highlights": key_highlights,
                    "processing": processing_metrics,
                },
            )

            return DocumentUploadResponse(
                id=saved.id,
                document_name=saved.document_name,
                document_type=saved.document_type,
                confidence=saved.confidence,
                reasoning=reasoning if isinstance(reasoning, str) else None,
                structured_data=saved.structured_data,
                table_data=saved.table_data,
                page_count=saved.page_count,
                word_count=saved.word_count,
                blob_url=saved.blob_url,
                status=saved.status,
                message="Extraction completed.",
                content_type=content_type,
                file_extension=extension,
                size_bytes=len(data),
                raw_text=saved.raw_text,
                cleaned_text=cleaned_text,
                quality=quality,
                script=script,
                entities=[DetectedEntity(**item) for item in entities if isinstance(item, dict)],
                key_highlights=[KeyHighlight(**item) for item in key_highlights],
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Universal extraction failed for %s: %s", document_name, exc)
            try:
                self.save_extraction(
                    extraction_id=record_id,
                    document_name=document_name,
                    document_type=document_type,
                    blob_url=blob_url,
                    status=ExtractionStatus.FAILED,
                    confidence=0.0,
                    structured_data={},
                    table_data={"columns": [], "rows": []},
                    raw_text=None,
                    page_count=0,
                    word_count=0,
                    owner_id=owner_id,
                    extra_fields={
                        "error": str(exc),
                        "content_type": content_type,
                        "file_extension": extension,
                        "size_bytes": len(data),
                        "blob_name": blob_name,
                    },
                )
            except Exception:  # noqa: BLE001
                logger.exception("Failed to persist failure status for %s", record_id)

            raise HTTPException(
                status_code=500,
                detail=f"Universal document extraction failed: {exc}",
            ) from exc

    def extract_raw_text(
        self,
        document_id: str,
        data: bytes | None = None,
        filename: str | None = None,
        extension: str | None = None,
    ) -> dict[str, Any]:
        """Extract text using the best available strategy for the file type.

        Returns ``{raw_text, page_count, word_count, ocr_confidence}``.
        """
        if not data:
            return {
                "raw_text": "",
                "page_count": 0,
                "word_count": 0,
                "ocr_confidence": 0.0,
            }

        name = filename or f"{document_id}.bin"
        ext = extension or _normalize_extension(name)
        if not ext:
            ext = ".pdf"

        logger.info("Extracting text for document_id=%s extension=%s", document_id, ext)
        return self.text_extractor.extract(filename=name, extension=ext, data=data)

    def _detect_document_type_internal(
        self,
        filename: str,
        raw_text: str,
    ) -> dict[str, Any]:
        return self.ai_extractor.detect_document_type(
            filename=filename,
            raw_text=raw_text,
        )

    def detect_document_type(
        self,
        filename: str | None = None,
        data: bytes | None = None,
        raw_text: str | None = None,
    ) -> DocumentTypeResponse:
        """Detect document type with Azure OpenAI (extracts text first if needed)."""
        name = _sanitize_filename(filename) if filename else "document"
        extension = validate_supported_file(filename or "document.pdf")

        text = (raw_text or "").strip()
        if not text and data:
            extracted = self.extract_raw_text(
                document_id="detect",
                data=data,
                filename=name,
                extension=extension,
            )
            text = str(extracted.get("raw_text") or "")

        if not text:
            return DocumentTypeResponse(
                document_type=DocumentType.GENERIC_DOCUMENT,
                confidence=0.0,
                reasoning="No extractable text available for classification.",
                document_name=name,
                message="Unable to detect type: empty text.",
            )

        result = self._detect_document_type_internal(name, text)
        return DocumentTypeResponse(
            document_type=result["document_type"],
            confidence=float(result["confidence"]),
            reasoning=result.get("reasoning"),
            document_name=name,
            message="Document type detected.",
        )

    def extract_structured_data(
        self,
        *,
        filename: str,
        raw_text: str,
        document_type: DocumentType | None = None,
    ) -> dict[str, Any]:
        """Dynamically extract meaningful fields via Azure OpenAI."""
        return self.ai_extractor.extract_structured_data(
            filename=filename,
            raw_text=raw_text,
            document_type=document_type,
        )

    def save_extraction(
        self,
        *,
        document_name: str,
        document_type: DocumentType | None = None,
        blob_url: str | None = None,
        status: ExtractionStatus = ExtractionStatus.PENDING,
        confidence: float | None = None,
        structured_data: dict[str, Any] | None = None,
        table_data: dict[str, Any] | None = None,
        raw_text: str | None = None,
        page_count: int = 0,
        word_count: int = 0,
        extraction_id: str | None = None,
        owner_id: str | None = None,
        extra_fields: dict[str, Any] | None = None,
    ) -> UniversalExtractionResponse:
        """Insert or update a universal extraction record."""
        now = _now()
        collection = universal_extractions_collection()

        table = table_data if table_data is not None else convert_to_table(structured_data)
        payload: dict[str, Any] = {
            "document_name": document_name,
            "document_type": document_type.value if document_type else None,
            "blob_url": blob_url,
            "status": status.value if isinstance(status, ExtractionStatus) else status,
            "confidence": confidence,
            "structured_data": structured_data if structured_data is not None else {},
            "table_data": table,
            "raw_text": raw_text,
            "page_count": int(page_count or 0),
            "word_count": int(word_count or 0),
            "updated_at": now,
        }
        if owner_id is not None:
            payload["owner_id"] = owner_id
        if extra_fields:
            payload.update(extra_fields)

        if extraction_id:
            try:
                oid = ObjectId(extraction_id)
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=400, detail="Invalid extraction id.") from exc

            result = collection.update_one(
                {"_id": oid},
                {"$set": payload, "$setOnInsert": {"created_at": now}},
                upsert=True,
            )
            record_id = str(result.upserted_id) if result.upserted_id else extraction_id
        else:
            payload["created_at"] = now
            payload["_id"] = ObjectId()
            collection.insert_one(payload)
            record_id = str(payload["_id"])

        stored = collection.find_one({"_id": ObjectId(record_id)})
        if not stored:
            return UniversalExtractionResponse(
                id=record_id,
                document_name=document_name,
                document_type=document_type,
                blob_url=blob_url,
                status=status,
                confidence=confidence,
                reasoning=(extra_fields or {}).get("classification_reasoning"),
                structured_data=structured_data or {},
                table_data=TableData(
                    columns=list(table.get("columns") or []),
                    rows=list(table.get("rows") or []),
                ),
                raw_text=raw_text,
                page_count=page_count,
                word_count=word_count,
                created_at=now,
                updated_at=now,
            )
        return _serialize_record(stored)

    def get_extraction(
        self,
        extraction_id: str,
        user: CurrentUser,
    ) -> UniversalExtractionResponse:
        """Fetch a single extraction by MongoDB ObjectId string."""
        try:
            oid = ObjectId(extraction_id)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail="Invalid extraction id.") from exc

        doc = universal_extractions_collection().find_one({"_id": oid})
        assert_owner_or_admin(doc, user)
        return _serialize_record(doc)

    def list_extractions(self, user: CurrentUser) -> UniversalExtractionListResponse:
        """List universal extraction records for history (lean payloads)."""
        cursor = universal_extractions_collection().find(
            owner_query(user),
            {
                "document_name": 1,
                "document_type": 1,
                "status": 1,
                "confidence": 1,
                "created_at": 1,
                "updated_at": 1,
                "page_count": 1,
                "word_count": 1,
                "script": 1,
                "quality": 1,
            },
        )
        records = list(cursor)
        records.sort(
            key=lambda item: item.get("created_at")
            or datetime.min.replace(tzinfo=timezone.utc),
            reverse=True,
        )
        items = [_serialize_record(doc, lean=True) for doc in records]
        return UniversalExtractionListResponse(items=items, total=len(items))

    def delete_extraction(
        self,
        extraction_id: str,
        user: CurrentUser,
    ) -> dict[str, Any]:
        """Delete an extraction record by id."""
        try:
            oid = ObjectId(extraction_id)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail="Invalid extraction id.") from exc

        doc = universal_extractions_collection().find_one({"_id": oid})
        assert_owner_or_admin(doc, user)
        universal_extractions_collection().delete_one({"_id": oid})
        return {"ok": True, "id": extraction_id, "message": "Extraction deleted."}
