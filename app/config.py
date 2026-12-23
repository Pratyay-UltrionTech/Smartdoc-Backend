from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    azure_api_version: str = "2024-12-01-preview"

    azure_blob_connection_string: str
    azure_storage_account: str
    azure_storage_container: str
    azure_storage_key: str

    azure_ocr_endpoint: str
    azure_ocr_key: str

    azure_openai_endpoint: str
    azure_openai_api_key: str
    azure_gpt_deployment: str
    azure_embedding_deployment: str

    azure_search_endpoint: str
    azure_search_api_key: str
    azure_search_index: str
    azure_multi_doc_index: str

    mongo_uri: str | None = None
    mongo_db_name: str | None = None

    admin_email: str = "Admin@ultriontech.com"
    admin_password: str = "Smartdoc123@"
    jwt_secret: str = "smartdoc-dev-jwt-secret-change-in-production"
    jwt_expire_hours: int = 24

    cors_origins: str = (
        "http://localhost:5173,"
        "http://localhost:5174,"
        "http://127.0.0.1:5173,"
        "http://127.0.0.1:5174,"
        "https://red-sea-05e21d30f.7.azurestaticapps.net,"
        "https://smartdoc.ultriontech.com"
    )

    embedding_dimensions: int = 1536
    chunk_size: int = 1000
    chunk_overlap: int = 150


@lru_cache
def get_settings() -> Settings:
    return Settings()
