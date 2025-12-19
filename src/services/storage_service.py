"""Object storage service using MinIO for persistent PDF storage."""

import io
from datetime import timedelta
from typing import Optional
from minio import Minio
from minio.error import S3Error
from src.config import get_settings


class StorageService:
    """Service for persistent object storage using MinIO."""

    _instance: Optional["StorageService"] = None
    _client: Optional[Minio] = None

    def __new__(cls) -> "StorageService":
        """Singleton pattern for storage service."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        """Initialize MinIO client."""
        if self._client is None:
            settings = get_settings()
            self._client = Minio(
                endpoint=settings.minio_endpoint,
                access_key=settings.minio_access_key,
                secret_key=settings.minio_secret_key,
                secure=settings.minio_secure,
            )
            self._bucket = settings.minio_bucket
            self._ensure_bucket_exists()

    def _ensure_bucket_exists(self) -> None:
        """Create bucket if it doesn't exist."""
        if not self._client.bucket_exists(self._bucket):
            self._client.make_bucket(self._bucket)

    def upload_file(
        self,
        file_content: bytes,
        object_name: str,
        content_type: str = "application/pdf",
        metadata: Optional[dict] = None,
    ) -> str:
        """Upload a file to MinIO.

        Args:
            file_content: File content as bytes
            object_name: Name/path for the object in storage
            content_type: MIME type of the file
            metadata: Optional metadata to attach

        Returns:
            Object name/path in storage
        """
        self._client.put_object(
            bucket_name=self._bucket,
            object_name=object_name,
            data=io.BytesIO(file_content),
            length=len(file_content),
            content_type=content_type,
            metadata=metadata or {},
        )
        return object_name

    def download_file(self, object_name: str) -> bytes:
        """Download a file from MinIO.

        Args:
            object_name: Name/path of the object in storage

        Returns:
            File content as bytes
        """
        response = self._client.get_object(self._bucket, object_name)
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()

    def get_presigned_url(
        self,
        object_name: str,
        expires: timedelta = timedelta(hours=1),
    ) -> str:
        """Get a presigned URL for downloading a file.

        Args:
            object_name: Name/path of the object
            expires: URL expiration time

        Returns:
            Presigned URL string
        """
        return self._client.presigned_get_object(
            bucket_name=self._bucket,
            object_name=object_name,
            expires=expires,
        )

    def list_files(self, prefix: str = "") -> list[dict]:
        """List files in storage.

        Args:
            prefix: Optional prefix to filter files

        Returns:
            List of file metadata
        """
        objects = self._client.list_objects(self._bucket, prefix=prefix)
        return [
            {
                "name": obj.object_name,
                "size": obj.size,
                "last_modified": obj.last_modified.isoformat() if obj.last_modified else None,
                "etag": obj.etag,
            }
            for obj in objects
        ]

    def delete_file(self, object_name: str) -> bool:
        """Delete a file from storage.

        Args:
            object_name: Name/path of the object to delete

        Returns:
            True if deletion was successful
        """
        self._client.remove_object(self._bucket, object_name)
        return True

    def file_exists(self, object_name: str) -> bool:
        """Check if a file exists in storage.

        Args:
            object_name: Name/path of the object

        Returns:
            True if file exists
        """
        try:
            self._client.stat_object(self._bucket, object_name)
            return True
        except S3Error:
            return False
