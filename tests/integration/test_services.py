"""Integration tests for services.

Tests Qdrant, Redis, and MinIO service integration.
"""

import pytest
from unittest.mock import patch, MagicMock


class TestVectorStoreService:
    """Integration tests for Qdrant vector store."""

    @patch("src.services.vector_store.QdrantClient")
    def test_ensure_collection_exists(self, mock_client_class, mock_qdrant_client):
        """Test collection creation on initialization."""
        mock_client_class.return_value = mock_qdrant_client

        from src.services.vector_store import VectorStoreService

        # Reset singleton
        VectorStoreService._instance = None
        VectorStoreService._client = None

        service = VectorStoreService()

        # Should check for existing collections
        mock_qdrant_client.get_collections.assert_called()

    @patch("src.services.vector_store.QdrantClient")
    def test_add_documents(self, mock_client_class):
        """Test adding documents to vector store."""
        mock_client = MagicMock()
        mock_client.get_collections.return_value.collections = []
        mock_client_class.return_value = mock_client

        from src.services.vector_store import VectorStoreService

        VectorStoreService._instance = None
        VectorStoreService._client = None

        service = VectorStoreService()

        texts = ["Document 1", "Document 2"]
        embeddings = [[0.1] * 1536, [0.2] * 1536]
        metadatas = [{"source": "test1.pdf"}, {"source": "test2.pdf"}]

        ids = service.add_documents(texts, embeddings, metadatas)

        assert len(ids) == 2
        mock_client.upsert.assert_called_once()

    @patch("src.services.vector_store.QdrantClient")
    def test_semantic_search(self, mock_client_class):
        """Test semantic search functionality."""
        mock_client = MagicMock()
        mock_client.get_collections.return_value.collections = []

        # Mock query_points results (newer qdrant-client API)
        mock_hit = MagicMock()
        mock_hit.id = "test-id"
        mock_hit.score = 0.95
        mock_hit.payload = {
            "content": "Test content",
            "source": "test.pdf",
            "page": 1,
        }
        mock_results = MagicMock()
        mock_results.points = [mock_hit]
        mock_client.query_points.return_value = mock_results
        mock_client_class.return_value = mock_client

        from src.services.vector_store import VectorStoreService

        VectorStoreService._instance = None
        VectorStoreService._client = None

        service = VectorStoreService()

        query_embedding = [0.1] * 768  # Gemini embedding dimension
        results = service.semantic_search(query_embedding, top_k=5)

        assert len(results) == 1
        assert results[0]["content"] == "Test content"
        assert results[0]["score"] == 0.95


class TestCacheService:
    """Integration tests for Redis cache service."""

    @patch("src.services.cache_service.redis")
    def test_session_creation(self, mock_redis):
        """Test session creation and retrieval."""
        mock_client = MagicMock()
        mock_redis.from_url.return_value = mock_client

        from src.services.cache_service import CacheService

        CacheService._instance = None
        CacheService._client = None

        service = CacheService()

        # Create session
        service.create_session("test-session", {"user": "test"})

        mock_client.setex.assert_called()

    @patch("src.services.cache_service.redis")
    def test_conversation_history(self, mock_redis):
        """Test conversation history management."""
        mock_client = MagicMock()
        mock_client.lrange.return_value = [
            '{"role": "user", "content": "Hello"}',
            '{"role": "assistant", "content": "Hi!"}',
        ]
        mock_redis.from_url.return_value = mock_client

        from src.services.cache_service import CacheService

        CacheService._instance = None
        CacheService._client = None

        service = CacheService()

        # Add message
        service.add_to_conversation("session-1", "user", "Hello")
        mock_client.rpush.assert_called()

        # Get conversation
        history = service.get_conversation("session-1")
        assert len(history) == 2

    @patch("src.services.cache_service.redis")
    def test_health_check(self, mock_redis):
        """Test Redis health check."""
        mock_client = MagicMock()
        mock_client.ping.return_value = True
        mock_redis.from_url.return_value = mock_client

        from src.services.cache_service import CacheService

        CacheService._instance = None
        CacheService._client = None

        service = CacheService()
        assert service.health_check() is True


class TestStorageService:
    """Integration tests for MinIO storage service."""

    @patch("src.services.storage_service.Minio")
    def test_upload_file(self, mock_minio_class):
        """Test file upload to MinIO."""
        mock_client = MagicMock()
        mock_client.bucket_exists.return_value = True
        mock_minio_class.return_value = mock_client

        from src.services.storage_service import StorageService

        StorageService._instance = None
        StorageService._client = None

        service = StorageService()

        content = b"Test PDF content"
        result = service.upload_file(content, "test.pdf")

        assert result == "test.pdf"
        mock_client.put_object.assert_called_once()

    @patch("src.services.storage_service.Minio")
    def test_list_files(self, mock_minio_class):
        """Test listing files from MinIO."""
        mock_client = MagicMock()
        mock_client.bucket_exists.return_value = True

        mock_object = MagicMock()
        mock_object.object_name = "documents/test.pdf"
        mock_object.size = 1024
        mock_object.last_modified = None
        mock_object.etag = "abc123"

        mock_client.list_objects.return_value = [mock_object]
        mock_minio_class.return_value = mock_client

        from src.services.storage_service import StorageService

        StorageService._instance = None
        StorageService._client = None

        service = StorageService()
        files = service.list_files()

        assert len(files) == 1
        assert files[0]["name"] == "documents/test.pdf"
