"""Unit tests for the RAG tool.

Tests document retrieval and LLM processing.
"""

import pytest
from unittest.mock import patch, MagicMock
from src.tools.rag_tool import search_documents, list_uploaded_documents, _rerank_with_llm


class TestRAGTool:
    """Test cases for RAG tool functionality."""

    def test_search_documents_schema(self):
        """Test search_documents tool has correct schema."""
        schema = search_documents.args_schema.model_json_schema()

        assert "query" in schema["properties"]
        assert "top_k" in schema["properties"]
        assert "use_reranking" in schema["properties"]

    def test_list_documents_schema(self):
        """Test list_uploaded_documents tool schema."""
        # list_uploaded_documents takes no arguments
        description = list_uploaded_documents.description
        assert "list" in description.lower() or "document" in description.lower()

    @patch("src.tools.rag_tool.EmbeddingService")
    @patch("src.tools.rag_tool.VectorStoreService")
    def test_search_documents_no_results(self, mock_vector_service, mock_embed_service):
        """Test search when no documents are found."""
        mock_embed_instance = MagicMock()
        mock_embed_instance.embed_query.return_value = [0.1] * 1536
        mock_embed_service.return_value = mock_embed_instance

        mock_vector_instance = MagicMock()
        mock_vector_instance.semantic_search.return_value = []
        mock_vector_service.return_value = mock_vector_instance

        result = search_documents.invoke({
            "query": "test query",
            "top_k": 5,
            "use_reranking": False,
        })

        assert "No relevant information found" in result

    @patch("src.tools.rag_tool.EmbeddingService")
    @patch("src.tools.rag_tool.VectorStoreService")
    def test_search_documents_with_results(self, mock_vector_service, mock_embed_service):
        """Test search with document results."""
        mock_embed_instance = MagicMock()
        mock_embed_instance.embed_query.return_value = [0.1] * 1536
        mock_embed_service.return_value = mock_embed_instance

        mock_results = [
            {
                "content": "Test document content about weather.",
                "score": 0.95,
                "source": "test.pdf",
                "page": 1,
            },
            {
                "content": "Another relevant section.",
                "score": 0.85,
                "source": "test.pdf",
                "page": 2,
            },
        ]

        mock_vector_instance = MagicMock()
        mock_vector_instance.semantic_search.return_value = mock_results
        mock_vector_service.return_value = mock_vector_instance

        result = search_documents.invoke({
            "query": "weather information",
            "top_k": 5,
            "use_reranking": False,
        })

        assert "test.pdf" in result
        assert "Result 1" in result
        assert "Result 2" in result

    @patch("src.tools.rag_tool.VectorStoreService")
    def test_list_documents_empty(self, mock_vector_service):
        """Test listing documents when none uploaded."""
        mock_vector_instance = MagicMock()
        mock_vector_instance.list_documents.return_value = []
        mock_vector_service.return_value = mock_vector_instance

        result = list_uploaded_documents.invoke({})

        assert "No documents" in result

    @patch("src.tools.rag_tool.VectorStoreService")
    def test_list_documents_with_files(self, mock_vector_service):
        """Test listing documents with uploaded files."""
        mock_documents = [
            {"name": "contract.pdf", "chunk_count": 15, "uploaded_at": "2024-01-15"},
            {"name": "report.pdf", "chunk_count": 8, "uploaded_at": "2024-01-16"},
        ]

        mock_vector_instance = MagicMock()
        mock_vector_instance.list_documents.return_value = mock_documents
        mock_vector_service.return_value = mock_vector_instance

        result = list_uploaded_documents.invoke({})

        assert "contract.pdf" in result
        assert "report.pdf" in result
        assert "15 chunks" in result

    @patch("src.tools.rag_tool.get_settings")
    @patch("src.tools.rag_tool.ChatGoogleGenerativeAI")
    def test_rerank_with_llm(self, mock_chat_class, mock_settings):
        """Test LLM reranking of search results."""
        mock_settings.return_value.google_api_key = "test-key"
        mock_settings.return_value.gemini_model = "gemini-2.0-flash"

        # Mock LLM response
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = '{"score": 8, "reason": "Highly relevant"}'
        mock_llm.invoke.return_value = mock_response
        mock_chat_class.return_value = mock_llm

        chunks = [
            {"content": "Relevant content", "score": 0.9},
            {"content": "Less relevant", "score": 0.7},
        ]

        result = _rerank_with_llm("test query", chunks, top_k=2)

        assert len(result) <= 2
        assert "rerank_score" in result[0]

    def test_search_documents_description(self):
        """Test search tool has proper description."""
        description = search_documents.description

        assert "search" in description.lower() or "retrieve" in description.lower()
        assert "document" in description.lower() or "pdf" in description.lower()


class TestRAGToolIntegration:
    """Integration-style tests for RAG tool."""

    @patch("src.tools.rag_tool.EmbeddingService")
    @patch("src.tools.rag_tool.VectorStoreService")
    def test_semantic_search_called_with_embedding(self, mock_vector, mock_embed):
        """Test that semantic search is called with query embedding."""
        mock_embed_instance = MagicMock()
        test_embedding = [0.1] * 1536
        mock_embed_instance.embed_query.return_value = test_embedding
        mock_embed.return_value = mock_embed_instance

        mock_vector_instance = MagicMock()
        mock_vector_instance.semantic_search.return_value = []
        mock_vector.return_value = mock_vector_instance

        search_documents.invoke({
            "query": "test",
            "top_k": 3,
            "use_reranking": False,
        })

        # Verify embedding was generated
        mock_embed_instance.embed_query.assert_called_once_with("test")

        # Verify semantic search was called with the embedding
        mock_vector_instance.semantic_search.assert_called_once()
        call_args = mock_vector_instance.semantic_search.call_args
        assert call_args.kwargs["query_embedding"] == test_embedding
