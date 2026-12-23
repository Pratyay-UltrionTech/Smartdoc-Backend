"""Keyword retrieval over the multi-doc Azure Search index."""

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from openai import AzureOpenAI

from app.config import Settings


class MultiDocChatService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.search = SearchClient(
            endpoint=settings.azure_search_endpoint,
            index_name=settings.azure_multi_doc_index,
            credential=AzureKeyCredential(settings.azure_search_api_key),
        )
        self.openai = AzureOpenAI(
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_api_version,
            azure_endpoint=settings.azure_openai_endpoint,
        )

    def query_chunks(self, question: str, blob_names: list[str], top_k: int = 20) -> list[dict]:
        if not blob_names:
            return []

        filters = " or ".join(
            f"metadata eq 'source:{name.replace(chr(39), chr(39)+chr(39))}'"
            for name in blob_names
        )
        results = self.search.search(
            search_text=question or "*",
            filter=filters,
            select=["content", "filename", "metadata"],
            top=top_k,
        )

        chunks: list[dict] = []
        for item in results:
            content = (item.get("content") or "").strip()
            if not content:
                continue
            chunks.append(
                {
                    "content": content,
                    "filename": item.get("filename") or "",
                    "metadata": item.get("metadata") or "",
                }
            )
        return chunks

    def answer(self, *, question: str, blob_names: list[str]) -> dict:
        chunks = self.query_chunks(question, blob_names, top_k=20)

        if not chunks:
            # Conversational / non-document messages shouldn't look like a failed search.
            if self._looks_conversational(question):
                return {
                    "answer": (
                        "Hi — I can answer questions using the documents you uploaded. "
                        "Ask about policy details, dates, amounts, terms, or anything else in those files."
                    ),
                    "sources": [],
                }
            return {
                "answer": (
                    "I could not find relevant content in the currently uploaded documents "
                    "for that question."
                ),
                "sources": [],
            }

        context = "\n\n---\n\n".join(
            f"[{chunk['filename']}]\n{chunk['content']}" for chunk in chunks
        )
        sources = sorted({chunk["filename"] for chunk in chunks if chunk["filename"]})

        system_prompt = (
            "You answer questions using MULTIPLE uploaded documents. "
            "Use only the provided excerpts. "
            "If the answer is not mentioned in the documents, say so clearly. "
            "Do not invent facts. Keep answers concise and grounded. "
            "Use plain text only — no markdown, no bold/italic markers, no bullet symbols like * or #."
        )
        user_prompt = (
            f"Question: {question}\n\n"
            f"Document excerpts:\n{context}\n\n"
            "Answer based only on the excerpts above."
        )

        response = self.openai.chat.completions.create(
            model=self.settings.azure_gpt_deployment,
            temperature=0.4,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        answer = (response.choices[0].message.content or "").strip()
        answer = self._strip_markdown(answer)
        return {"answer": answer, "sources": sources}

    @staticmethod
    def _looks_conversational(question: str) -> bool:
        text = " ".join(question.lower().strip().split())
        greetings = {
            "hi",
            "hey",
            "hello",
            "hi there",
            "hey there",
            "hello there",
            "good morning",
            "good afternoon",
            "good evening",
            "thanks",
            "thank you",
            "ok",
            "okay",
        }
        return text in greetings

    @staticmethod
    def _strip_markdown(text: str) -> str:
        cleaned = text.replace("**", "").replace("__", "")
        cleaned = cleaned.replace("`", "")
        return cleaned

