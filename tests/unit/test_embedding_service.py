"""Unit tests for embedding service.

Tests embedding generation functionality.
"""

from unittest.mock import patch, MagicMock


class TestEmbeddingService:
    """Test cases for EmbeddingService."""

    @patch("src.services.embedding_service.GoogleGenerativeAIEmbeddings")
    @patch("src.services.embedding_service.get_settings")
    def test_initialization(self, mock_settings, mock_embed_class):
        """Test embedding service initialization."""
        mock_settings.return_value.gemini_embedding_model = "models/text-embedding-004"
        mock_settings.return_value.google_api_key = "test-key"

        # Reset singleton
        from src.services.embedding_service import EmbeddingService
        EmbeddingService._instance = None
        EmbeddingService._embeddings = None

        mock_embeddings = MagicMock()
        mock_embed_class.return_value = mock_embeddings

        service = EmbeddingService()

        mock_embed_class.assert_called_once_with(
            model="models/text-embedding-004",
            google_api_key="test-key",
        )

    @patch("src.services.embedding_service.GoogleGenerativeAIEmbeddings")
    @patch("src.services.embedding_service.get_settings")
    def test_singleton_pattern(self, mock_settings, mock_embed_class):
        """Test that EmbeddingService follows singleton pattern."""
        mock_settings.return_value.gemini_embedding_model = "models/text-embedding-004"
        mock_settings.return_value.google_api_key = "test-key"

        # Reset singleton
        from src.services.embedding_service import EmbeddingService
        EmbeddingService._instance = None
        EmbeddingService._embeddings = None

        service1 = EmbeddingService()
        service2 = EmbeddingService()

        assert service1 is service2

    @patch("src.services.embedding_service.GoogleGenerativeAIEmbeddings")
    @patch("src.services.embedding_service.get_settings")
    def test_embeddings_property(self, mock_settings, mock_embed_class):
        """Test embeddings property returns the model."""
        mock_settings.return_value.gemini_embedding_model = "models/text-embedding-004"
        mock_settings.return_value.google_api_key = "test-key"

        from src.services.embedding_service import EmbeddingService
        EmbeddingService._instance = None
        EmbeddingService._embeddings = None

        mock_embeddings = MagicMock()
        mock_embed_class.return_value = mock_embeddings

        service = EmbeddingService()

        assert service.embeddings == mock_embeddings

    @patch("src.services.embedding_service.GoogleGenerativeAIEmbeddings")
    @patch("src.services.embedding_service.get_settings")
    def test_embed_query(self, mock_settings, mock_embed_class):
        """Test embedding a single query."""
        mock_settings.return_value.gemini_embedding_model = "models/text-embedding-004"
        mock_settings.return_value.google_api_key = "test-key"

        from src.services.embedding_service import EmbeddingService
        EmbeddingService._instance = None
        EmbeddingService._embeddings = None

        mock_embeddings = MagicMock()
        mock_embeddings.embed_query.return_value = [0.1, 0.2, 0.3]
        mock_embed_class.return_value = mock_embeddings

        service = EmbeddingService()
        result = service.embed_query("test query")

        mock_embeddings.embed_query.assert_called_once_with("test query")
        assert result == [0.1, 0.2, 0.3]

    @patch("src.services.embedding_service.GoogleGenerativeAIEmbeddings")
    @patch("src.services.embedding_service.get_settings")
    def test_embed_documents(self, mock_settings, mock_embed_class):
        """Test embedding multiple documents."""
        mock_settings.return_value.gemini_embedding_model = "models/text-embedding-004"
        mock_settings.return_value.google_api_key = "test-key"

        from src.services.embedding_service import EmbeddingService
        EmbeddingService._instance = None
        EmbeddingService._embeddings = None

        mock_embeddings = MagicMock()
        mock_embeddings.embed_documents.return_value = [[0.1, 0.2], [0.3, 0.4]]
        mock_embed_class.return_value = mock_embeddings

        service = EmbeddingService()
        texts = ["doc 1", "doc 2"]
        result = service.embed_documents(texts)

        mock_embeddings.embed_documents.assert_called_once_with(texts)
        assert result == [[0.1, 0.2], [0.3, 0.4]]

    @patch("src.services.embedding_service.GoogleGenerativeAIEmbeddings")
    @patch("src.services.embedding_service.get_settings")
    def test_dimension_property(self, mock_settings, mock_embed_class):
        """Test dimension property returns correct value."""
        mock_settings.return_value.gemini_embedding_model = "models/text-embedding-004"
        mock_settings.return_value.google_api_key = "test-key"
        mock_settings.return_value.embedding_dimension = 768

        from src.services.embedding_service import EmbeddingService
        EmbeddingService._instance = None
        EmbeddingService._embeddings = None

        service = EmbeddingService()

        assert service.dimension == 768
