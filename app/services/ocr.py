from io import BytesIO
from typing import Any

from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.core.credentials import AzureKeyCredential

from app.config import Settings


class OcrService:
    def __init__(self, settings: Settings) -> None:
        self.client = DocumentIntelligenceClient(
            endpoint=settings.azure_ocr_endpoint,
            credential=AzureKeyCredential(settings.azure_ocr_key),
        )

    def analyze(self, data: bytes) -> dict[str, Any]:
        poller = self.client.begin_analyze_document(
            model_id="prebuilt-layout",
            body=BytesIO(data),
            content_type="application/octet-stream",
        )
        result = poller.result()

        pages: list[dict[str, Any]] = []
        for page in result.pages or []:
            words: list[dict[str, Any]] = []
            for word in page.words or []:
                if not word.content:
                    continue
                words.append(
                    {
                        "content": word.content,
                        "polygon": list(word.polygon or []),
                    }
                )

            # Fallback to lines when words are unavailable
            if not words:
                for line in page.lines or []:
                    if not line.content:
                        continue
                    words.append(
                        {
                            "content": line.content,
                            "polygon": list(line.polygon or []),
                        }
                    )

            pages.append(
                {
                    "page_number": page.page_number or 1,
                    "width": float(page.width or 1),
                    "height": float(page.height or 1),
                    "unit": str(page.unit or "inch"),
                    "words": words,
                }
            )

        text = (result.content or "").strip()
        if not text:
            text_parts: list[str] = []
            for page in pages:
                joined = " ".join(word["content"] for word in page["words"])
                if joined:
                    text_parts.append(joined)
            text = "\n\n".join(text_parts).strip()

        return {"text": text, "pages": pages}
