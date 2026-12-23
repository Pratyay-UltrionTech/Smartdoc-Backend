from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    VectorSearch,
    VectorSearchProfile,
)
from azure.search.documents.models import VectorizedQuery

from app.config import Settings


class SearchService:
    """Uses the existing smartdoc-index schema:
    id, content, embedding (1536), metadata
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.index_name = settings.azure_search_index
        self.credential = AzureKeyCredential(settings.azure_search_api_key)
        self.index_client = SearchIndexClient(
            endpoint=settings.azure_search_endpoint,
            credential=self.credential,
        )
        self.search_client = SearchClient(
            endpoint=settings.azure_search_endpoint,
            index_name=self.index_name,
            credential=self.credential,
        )

    def ensure_index(self, dimensions: int) -> None:
        if dimensions != 1536:
            raise ValueError(
                f"Existing index expects 1536-dim embeddings, got {dimensions}."
            )

        index = self.index_client.get_index(self.index_name)
        field_names = {field.name for field in index.fields}
        required = {"id", "content", "embedding", "metadata"}
        missing = required - field_names
        if missing:
            raise ValueError(
                f"Index '{self.index_name}' is missing required fields: {sorted(missing)}"
            )

        # Existing index has an HNSW algorithm named "default" but no profile
        # linked to the embedding field. Attach one in-place (no new index).
        vector_search = index.vector_search or VectorSearch()
        profiles = list(vector_search.profiles or [])
        algorithms = list(vector_search.algorithms or [])

        if not any(algo.name == "default" for algo in algorithms):
            algorithms.append(HnswAlgorithmConfiguration(name="default"))

        if not any(profile.name == "default-profile" for profile in profiles):
            profiles.append(
                VectorSearchProfile(
                    name="default-profile",
                    algorithm_configuration_name="default",
                )
            )

        vector_search.algorithms = algorithms
        vector_search.profiles = profiles
        index.vector_search = vector_search

        for field in index.fields:
            if field.name == "embedding" and not field.vector_search_profile_name:
                field.vector_search_profile_name = "default-profile"

        self.index_client.create_or_update_index(index)

    def delete_by_metadata(self, metadata: str) -> int:
        results = self.search_client.search(
            search_text="*",
            filter=f"metadata eq '{metadata}'",
            select=["id"],
            top=1000,
        )
        ids = [{"id": item["id"]} for item in results if item.get("id")]
        for start in range(0, len(ids), 50):
            self.search_client.delete_documents(documents=ids[start : start + 50])
        return len(ids)

    def upsert_chunks(self, documents: list[dict]) -> None:
        if not documents:
            return
        self.search_client.upload_documents(documents=documents)

    def vector_search(
        self,
        *,
        query_vector: list[float],
        document_id: str,
        top_k: int = 12,
    ) -> list[str]:
        vector_query = VectorizedQuery(
            vector=query_vector,
            k_nearest_neighbors=top_k,
            fields="embedding",
        )
        results = self.search_client.search(
            search_text="*",
            vector_queries=[vector_query],
            filter=f"metadata eq '{document_id}'",
            select=["content", "id"],
            top=top_k,
        )

        chunks: list[tuple[str, str]] = []
        for item in results:
            content = item.get("content") or ""
            doc_id = item.get("id") or ""
            if content:
                chunks.append((doc_id, content))

        chunks.sort(key=lambda pair: pair[0])
        return [content for _, content in chunks]

    def vector_search_in(
        self,
        *,
        query_vector: list[float],
        query_text: str,
        metadata_values: list[str],
        top_k: int = 8,
    ) -> list[dict[str, str]]:
        """Hybrid search restricted to chunks whose metadata is one of ``metadata_values``."""
        if not metadata_values:
            return []
        safe_values = ",".join(value.replace("'", "''") for value in metadata_values)
        vector_query = VectorizedQuery(
            vector=query_vector,
            k_nearest_neighbors=max(top_k * 3, 20),
            fields="embedding",
        )
        results = self.search_client.search(
            search_text=query_text or "*",
            vector_queries=[vector_query],
            filter=f"search.in(metadata, '{safe_values}', ',')",
            select=["content", "id", "metadata"],
            top=top_k,
        )
        return [
            {
                "id": str(item.get("id") or ""),
                "content": str(item.get("content") or ""),
                "metadata": str(item.get("metadata") or ""),
            }
            for item in results
            if item.get("content")
        ]
