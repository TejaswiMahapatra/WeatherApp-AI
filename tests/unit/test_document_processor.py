"""Unit tests for document processor.

Tests PDF processing, chunking, and indexing.
"""

import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path
from src.services.document_processor import DocumentProcessor


class TestDocumentProcessor:
    """Test cases for DocumentProcessor."""

    @patch("src.services.document_processor.CacheService")
    @patch("src.services.document_processor.StorageService")
    @patch("src.services.document_processor.VectorStoreService")
    @patch("src.services.document_processor.EmbeddingService")
    @patch("src.services.document_processor.get_settings")
    def test_initialization(
        self, mock_settings, mock_embed, mock_vector, mock_storage, mock_cache
    ):
        """Test DocumentProcessor initializes all services."""
        mock_settings.return_value.chunk_size = 1000
        mock_settings.return_value.chunk_overlap = 200

        processor = DocumentProcessor()

        assert processor._embedding_service is not None
        assert processor._vector_store is not None
        assert processor._storage_service is not None
        assert processor._cache_service is not None
        assert processor._text_splitter is not None

    @patch("src.services.document_processor.CacheService")
    @patch("src.services.document_processor.StorageService")
    @patch("src.services.document_processor.VectorStoreService")
    @patch("src.services.document_processor.EmbeddingService")
    @patch("src.services.document_processor.get_settings")
    def test_generate_document_id(
        self, mock_settings, mock_embed, mock_vector, mock_storage, mock_cache
    ):
        """Test document ID generation from content hash."""
        mock_settings.return_value.chunk_size = 1000
        mock_settings.return_value.chunk_overlap = 200

        processor = DocumentProcessor()

        content = b"test content"
        filename = "test_document.pdf"

        doc_id = processor._generate_document_id(content, filename)

        assert doc_id.startswith("test_document_")
        assert len(doc_id) > len("test_document_")

    @patch("src.services.document_processor.CacheService")
    @patch("src.services.document_processor.StorageService")
    @patch("src.services.document_processor.VectorStoreService")
    @patch("src.services.document_processor.EmbeddingService")
    @patch("src.services.document_processor.get_settings")
    def test_generate_document_id_same_content_same_id(
        self, mock_settings, mock_embed, mock_vector, mock_storage, mock_cache
    ):
        """Test same content generates same document ID."""
        mock_settings.return_value.chunk_size = 1000
        mock_settings.return_value.chunk_overlap = 200

        processor = DocumentProcessor()

        content = b"identical content"
        filename = "doc.pdf"

        id1 = processor._generate_document_id(content, filename)
        id2 = processor._generate_document_id(content, filename)

        assert id1 == id2

    @patch("src.services.document_processor.CacheService")
    @patch("src.services.document_processor.StorageService")
    @patch("src.services.document_processor.VectorStoreService")
    @patch("src.services.document_processor.EmbeddingService")
    @patch("src.services.document_processor.get_settings")
    def test_generate_document_id_different_content_different_id(
        self, mock_settings, mock_embed, mock_vector, mock_storage, mock_cache
    ):
        """Test different content generates different document ID."""
        mock_settings.return_value.chunk_size = 1000
        mock_settings.return_value.chunk_overlap = 200

        processor = DocumentProcessor()

        filename = "doc.pdf"
        id1 = processor._generate_document_id(b"content1", filename)
        id2 = processor._generate_document_id(b"content2", filename)

        assert id1 != id2

    @patch("src.services.document_processor.PdfReader")
    @patch("src.services.document_processor.CacheService")
    @patch("src.services.document_processor.StorageService")
    @patch("src.services.document_processor.VectorStoreService")
    @patch("src.services.document_processor.EmbeddingService")
    @patch("src.services.document_processor.get_settings")
    def test_extract_text_from_pdf(
        self, mock_settings, mock_embed, mock_vector, mock_storage, mock_cache, mock_reader
    ):
        """Test PDF text extraction."""
        mock_settings.return_value.chunk_size = 1000
        mock_settings.return_value.chunk_overlap = 200

        # Mock PDF reader
        mock_page1 = MagicMock()
        mock_page1.extract_text.return_value = "Page 1 content"
        mock_page2 = MagicMock()
        mock_page2.extract_text.return_value = "Page 2 content"
        mock_reader.return_value.pages = [mock_page1, mock_page2]

        processor = DocumentProcessor()
        pages = processor._extract_text_from_pdf(b"pdf content")

        assert len(pages) == 2
        assert pages[0]["page_num"] == 1
        assert pages[0]["text"] == "Page 1 content"
        assert pages[1]["page_num"] == 2

    @patch("src.services.document_processor.PdfReader")
    @patch("src.services.document_processor.CacheService")
    @patch("src.services.document_processor.StorageService")
    @patch("src.services.document_processor.VectorStoreService")
    @patch("src.services.document_processor.EmbeddingService")
    @patch("src.services.document_processor.get_settings")
    def test_extract_text_from_pdf_skips_empty_pages(
        self, mock_settings, mock_embed, mock_vector, mock_storage, mock_cache, mock_reader
    ):
        """Test PDF extraction skips empty pages."""
        mock_settings.return_value.chunk_size = 1000
        mock_settings.return_value.chunk_overlap = 200

        mock_page1 = MagicMock()
        mock_page1.extract_text.return_value = "Content"
        mock_page2 = MagicMock()
        mock_page2.extract_text.return_value = ""  # Empty page
        mock_page3 = MagicMock()
        mock_page3.extract_text.return_value = "   "  # Whitespace only
        mock_reader.return_value.pages = [mock_page1, mock_page2, mock_page3]

        processor = DocumentProcessor()
        pages = processor._extract_text_from_pdf(b"pdf content")

        assert len(pages) == 1

    @patch("src.services.document_processor.CacheService")
    @patch("src.services.document_processor.StorageService")
    @patch("src.services.document_processor.VectorStoreService")
    @patch("src.services.document_processor.EmbeddingService")
    @patch("src.services.document_processor.get_settings")
    def test_chunk_document(
        self, mock_settings, mock_embed, mock_vector, mock_storage, mock_cache
    ):
        """Test document chunking with metadata."""
        mock_settings.return_value.chunk_size = 100
        mock_settings.return_value.chunk_overlap = 20

        processor = DocumentProcessor()

        pages = [
            {"page_num": 1, "text": "This is page 1 content. " * 10},
            {"page_num": 2, "text": "This is page 2 content. " * 10},
        ]

        chunks, metadatas = processor._chunk_document(
            pages=pages,
            document_id="test_doc",
            filename="test.pdf",
            storage_path="documents/test_doc/test.pdf"
        )

        assert len(chunks) > 0
        assert len(chunks) == len(metadatas)
        assert all(m["document_id"] == "test_doc" for m in metadatas)
        assert all(m["source"] == "test.pdf" for m in metadatas)

    @patch("src.services.document_processor.PdfReader")
    @patch("src.services.document_processor.CacheService")
    @patch("src.services.document_processor.StorageService")
    @patch("src.services.document_processor.VectorStoreService")
    @patch("src.services.document_processor.EmbeddingService")
    @patch("src.services.document_processor.get_settings")
    def test_process_and_index_already_indexed(
        self, mock_settings, mock_embed, mock_vector, mock_storage, mock_cache, mock_reader
    ):
        """Test process_and_index returns early for already indexed documents."""
        mock_settings.return_value.chunk_size = 1000
        mock_settings.return_value.chunk_overlap = 200

        mock_cache_instance = MagicMock()
        mock_cache_instance.get_document_status.return_value = {
            "status": "indexed",
            "chunks": 5
        }
        mock_cache.return_value = mock_cache_instance

        processor = DocumentProcessor()
        result = processor.process_and_index(b"content", "test.pdf")

        # The result contains cached_status spread after "already_indexed",
        # so we check for the message indicating early return
        assert result.get("message") == "Document was previously indexed"
        mock_storage.return_value.upload_file.assert_not_called()

    @patch("src.services.document_processor.PdfReader")
    @patch("src.services.document_processor.CacheService")
    @patch("src.services.document_processor.StorageService")
    @patch("src.services.document_processor.VectorStoreService")
    @patch("src.services.document_processor.EmbeddingService")
    @patch("src.services.document_processor.get_settings")
    def test_process_and_index_success(
        self, mock_settings, mock_embed, mock_vector, mock_storage, mock_cache, mock_reader
    ):
        """Test successful document processing and indexing."""
        mock_settings.return_value.chunk_size = 1000
        mock_settings.return_value.chunk_overlap = 200

        # Cache returns no existing status
        mock_cache_instance = MagicMock()
        mock_cache_instance.get_document_status.return_value = None
        mock_cache.return_value = mock_cache_instance

        # PDF extraction
        mock_page = MagicMock()
        mock_page.extract_text.return_value = "Test document content " * 50
        mock_reader.return_value.pages = [mock_page]

        # Embedding service
        mock_embed_instance = MagicMock()
        mock_embed_instance.embed_documents.return_value = [[0.1] * 768]
        mock_embed.return_value = mock_embed_instance

        # Vector store
        mock_vector_instance = MagicMock()
        mock_vector_instance.add_documents.return_value = ["id1"]
        mock_vector.return_value = mock_vector_instance

        processor = DocumentProcessor()
        result = processor.process_and_index(b"content", "test.pdf")

        assert result["status"] == "indexed"
        assert result["pages"] == 1
        assert "chunks" in result
        mock_storage.return_value.upload_file.assert_called_once()

    @patch("src.services.document_processor.PdfReader")
    @patch("src.services.document_processor.CacheService")
    @patch("src.services.document_processor.StorageService")
    @patch("src.services.document_processor.VectorStoreService")
    @patch("src.services.document_processor.EmbeddingService")
    @patch("src.services.document_processor.get_settings")
    def test_process_and_index_empty_pdf(
        self, mock_settings, mock_embed, mock_vector, mock_storage, mock_cache, mock_reader
    ):
        """Test processing fails for PDF with no extractable text."""
        mock_settings.return_value.chunk_size = 1000
        mock_settings.return_value.chunk_overlap = 200

        mock_cache_instance = MagicMock()
        mock_cache_instance.get_document_status.return_value = None
        mock_cache.return_value = mock_cache_instance

        # Empty PDF
        mock_reader.return_value.pages = []

        processor = DocumentProcessor()

        with pytest.raises(ValueError, match="no extractable text"):
            processor.process_and_index(b"content", "empty.pdf")

    @patch("src.services.document_processor.CacheService")
    @patch("src.services.document_processor.StorageService")
    @patch("src.services.document_processor.VectorStoreService")
    @patch("src.services.document_processor.EmbeddingService")
    @patch("src.services.document_processor.get_settings")
    def test_process_from_path_file_not_found(
        self, mock_settings, mock_embed, mock_vector, mock_storage, mock_cache
    ):
        """Test process_from_path raises error for missing file."""
        mock_settings.return_value.chunk_size = 1000
        mock_settings.return_value.chunk_overlap = 200

        processor = DocumentProcessor()

        with pytest.raises(FileNotFoundError):
            processor.process_from_path("/nonexistent/path/file.pdf")

    @patch("src.services.document_processor.CacheService")
    @patch("src.services.document_processor.StorageService")
    @patch("src.services.document_processor.VectorStoreService")
    @patch("src.services.document_processor.EmbeddingService")
    @patch("src.services.document_processor.get_settings")
    def test_process_from_path_not_pdf(
        self, mock_settings, mock_embed, mock_vector, mock_storage, mock_cache, tmp_path
    ):
        """Test process_from_path raises error for non-PDF files."""
        mock_settings.return_value.chunk_size = 1000
        mock_settings.return_value.chunk_overlap = 200

        # Create a non-PDF file
        test_file = tmp_path / "test.txt"
        test_file.write_text("not a pdf")

        processor = DocumentProcessor()

        with pytest.raises(ValueError, match="Not a PDF file"):
            processor.process_from_path(str(test_file))

    @patch("src.services.document_processor.CacheService")
    @patch("src.services.document_processor.StorageService")
    @patch("src.services.document_processor.VectorStoreService")
    @patch("src.services.document_processor.EmbeddingService")
    @patch("src.services.document_processor.get_settings")
    def test_get_document_info(
        self, mock_settings, mock_embed, mock_vector, mock_storage, mock_cache
    ):
        """Test getting document info from cache."""
        mock_settings.return_value.chunk_size = 1000
        mock_settings.return_value.chunk_overlap = 200

        mock_cache_instance = MagicMock()
        mock_cache_instance.get_document_status.return_value = {"status": "indexed"}
        mock_cache.return_value = mock_cache_instance

        processor = DocumentProcessor()
        info = processor.get_document_info("test_doc_id")

        assert info["status"] == "indexed"
        mock_cache_instance.get_document_status.assert_called_with("test_doc_id")

    @patch("src.services.document_processor.CacheService")
    @patch("src.services.document_processor.StorageService")
    @patch("src.services.document_processor.VectorStoreService")
    @patch("src.services.document_processor.EmbeddingService")
    @patch("src.services.document_processor.get_settings")
    def test_list_indexed_documents(
        self, mock_settings, mock_embed, mock_vector, mock_storage, mock_cache
    ):
        """Test listing indexed documents."""
        mock_settings.return_value.chunk_size = 1000
        mock_settings.return_value.chunk_overlap = 200

        mock_vector_instance = MagicMock()
        mock_vector_instance.list_documents.return_value = [
            {"name": "doc1.pdf", "chunk_count": 10},
            {"name": "doc2.pdf", "chunk_count": 5},
        ]
        mock_vector.return_value = mock_vector_instance

        processor = DocumentProcessor()
        docs = processor.list_indexed_documents()

        assert len(docs) == 2
        assert docs[0]["name"] == "doc1.pdf"

    @patch("src.services.document_processor.CacheService")
    @patch("src.services.document_processor.StorageService")
    @patch("src.services.document_processor.VectorStoreService")
    @patch("src.services.document_processor.EmbeddingService")
    @patch("src.services.document_processor.get_settings")
    def test_get_stats(
        self, mock_settings, mock_embed, mock_vector, mock_storage, mock_cache
    ):
        """Test getting processing statistics."""
        mock_settings.return_value.chunk_size = 1000
        mock_settings.return_value.chunk_overlap = 200

        mock_vector_instance = MagicMock()
        mock_vector_instance.get_collection_info.return_value = {"vectors_count": 100}
        mock_vector.return_value = mock_vector_instance

        mock_storage_instance = MagicMock()
        mock_storage_instance.list_files.return_value = [
            {"name": "doc1.pdf"},
            {"name": "doc2.pdf"},
            {"name": "doc3.txt"},  # Not a PDF
        ]
        mock_storage.return_value = mock_storage_instance

        mock_cache_instance = MagicMock()
        mock_cache_instance.health_check.return_value = True
        mock_cache.return_value = mock_cache_instance

        processor = DocumentProcessor()
        stats = processor.get_stats()

        assert stats["vector_store"]["vectors_count"] == 100
        assert stats["storage"]["total_files"] == 2  # Only PDFs
        assert stats["cache_healthy"] is True
