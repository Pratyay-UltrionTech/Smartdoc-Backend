from datetime import datetime, timedelta, timezone
from uuid import uuid4

from azure.storage.blob import (
    BlobSasPermissions,
    BlobServiceClient,
    ContentSettings,
    generate_blob_sas,
)

from app.config import Settings


class BlobStorageService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = BlobServiceClient.from_connection_string(
            settings.azure_blob_connection_string
        )
        self.container = settings.azure_storage_container

    def upload(self, filename: str, data: bytes, content_type: str) -> dict[str, str]:
        safe_name = filename.replace("\\", "/").split("/")[-1]
        blob_name = f"documents/{datetime.now(timezone.utc):%Y/%m/%d}/{uuid4().hex}_{safe_name}"
        return self.upload_as(blob_name, data, content_type)

    def upload_as(self, blob_name: str, data: bytes, content_type: str) -> dict[str, str]:
        blob_client = self.client.get_blob_client(
            container=self.container,
            blob=blob_name,
        )
        blob_client.upload_blob(
            data,
            overwrite=True,
            content_settings=ContentSettings(
                content_type=content_type or "application/octet-stream"
            ),
        )
        return {
            "blob_name": blob_name,
            "blob_url": self.get_sas_url(blob_name),
        }

    def download(self, blob_name: str) -> bytes:
        blob_client = self.client.get_blob_client(
            container=self.container,
            blob=blob_name,
        )
        return blob_client.download_blob().readall()

    def delete(self, blob_name: str) -> None:
        blob_client = self.client.get_blob_client(
            container=self.container,
            blob=blob_name,
        )
        blob_client.delete_blob(delete_snapshots="include")

    def get_sas_url(self, blob_name: str, hours: int = 24) -> str:
        sas = generate_blob_sas(
            account_name=self.settings.azure_storage_account,
            container_name=self.container,
            blob_name=blob_name,
            account_key=self.settings.azure_storage_key,
            permission=BlobSasPermissions(read=True),
            expiry=datetime.now(timezone.utc) + timedelta(hours=hours),
        )
        return (
            f"https://{self.settings.azure_storage_account}.blob.core.windows.net/"
            f"{self.container}/{blob_name}?{sas}"
        )
