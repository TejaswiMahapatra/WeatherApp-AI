"""Document processor for PDF ingestion, storage, and indexing."""

import hashlib
import io
from datetime import datetime
from pathlib import Path
from typing import Optional
from uuid import uuid4
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import get_settings
from src.services.embedding_service import EmbeddingService
from src.services.vector_store import VectorStoreService
from src.services.storage_service import StorageService
from src.services.cache_service import CacheService


class DocumentProcessor:
    """Service for processing, storing, and indexing PDF documents.

    Architecture:
    - MinIO: Persistent PDF file storage
    - Qdrant: Vector embeddings for semantic search
    - Redis: Processing status cache and session management

    The RAG system can query from:
    1. Previously indexed documents in Qdrant
    2. Newly uploaded documents in real-time
    """

    def __init__(self) -> None:
        """Initialize document processor with all services."""
        self._settings = get_settings()
        self._embedding_service = EmbeddingService()
        self._vector_store = VectorStoreService()
        self._storage_service = StorageService()
        self._cache_service = CacheService()

        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def _generate_document_id(self, content: bytes, filename: str) -> str:
        """Generate unique document ID based on content hash.

        Args:
            content: File content bytes
            filename: Original filename

        Returns:
            Unique document identifier
        """
        content_hash = hashlib.sha256(content).hexdigest()[:16]
        return f"{Path(filename).stem}_{content_hash}"

    def _extract_text_from_pdf(self, pdf_content: bytes) -> list[dict]:
        """Extract text from PDF with page information.

        Args:
            pdf_content: PDF file content as bytes

        Returns:
            List of dicts with page_num and text
        """
        reader = PdfReader(io.BytesIO(pdf_content))
        pages = []

        for page_num, page in enumerate(reader.pages, 1):
            text = page.extract_text()
            if text and text.strip():
                pages.append({
                    "page_num": page_num,
                    "text": text,
                })

        return pages

    def _chunk_document(
        self,
        pages: list[dict],
        document_id: str,
        filename: str,
        storage_path: str,
    ) -> tuple[list[str], list[dict]]:
        """Chunk document text while preserving metadata.

        Args:
            pages: List of page dicts with text
            document_id: Unique document identifier
            filename: Original filename
            storage_path: Path in MinIO storage

        Returns:
            Tuple of (chunks, metadatas)
        """
        chunks = []
        metadatas = []

        for page in pages:
            page_chunks = self._text_splitter.split_text(page["text"])

            for chunk_idx, chunk in enumerate(page_chunks):
                chunks.append(chunk)
                metadatas.append({
                    "document_id": document_id,
                    "source": filename,
                    "storage_path": storage_path,
                    "page": page["page_num"],
                    "chunk_index": chunk_idx,
                    "indexed_at": datetime.utcnow().isoformat(),
                })

        return chunks, metadatas

    def process_and_index(
        self,
        file_content: bytes,
        filename: str,
        session_id: Optional[str] = None,
    ) -> dict:
        """Process PDF: store in MinIO and index in Qdrant.

        This is the main entry point for document processing.
        Documents are stored persistently and available for future RAG queries.

        Args:
            file_content: PDF file content as bytes
            filename: Original filename
            session_id: Optional session ID for tracking

        Returns:
            Processing result with document info
        """
        # Generate unique document ID
        document_id = self._generate_document_id(file_content, filename)

        # Check if already processed (cached status)
        cached_status = self._cache_service.get_document_status(document_id)
        if cached_status and cached_status.get("status") == "indexed":
            return {
                "document_id": document_id,
                "filename": filename,
                "status": "already_indexed",
                "message": "Document was previously indexed",
                **cached_status,
            }

        # Update status: processing
        self._cache_service.cache_document_status(
            document_id,
            status="processing",
            metadata={"filename": filename, "started_at": datetime.utcnow().isoformat()},
        )

        try:
            # Step 1: Store PDF in MinIO
            storage_path = f"documents/{document_id}/{filename}"
            self._storage_service.upload_file(
                file_content=file_content,
                object_name=storage_path,
                content_type="application/pdf",
                metadata={"document_id": document_id, "original_filename": filename},
            )

            # Step 2: Extract text from PDF
            pages = self._extract_text_from_pdf(file_content)
            if not pages:
                raise ValueError("PDF contains no extractable text")

            # Step 3: Chunk the document
            chunks, metadatas = self._chunk_document(
                pages=pages,
                document_id=document_id,
                filename=filename,
                storage_path=storage_path,
            )

            # Step 4: Generate embeddings
            embeddings = self._embedding_service.embed_documents(chunks)

            # Step 5: Store in Qdrant vector database
            vector_ids = self._vector_store.add_documents(
                texts=chunks,
                embeddings=embeddings,
                metadatas=metadatas,
            )

            # Update status: indexed
            result = {
                "document_id": document_id,
                "filename": filename,
                "storage_path": storage_path,
                "pages": len(pages),
                "chunks": len(chunks),
                "vector_ids": vector_ids,
                "status": "indexed",
                "indexed_at": datetime.utcnow().isoformat(),
            }

            self._cache_service.cache_document_status(
                document_id,
                status="indexed",
                metadata=result,
            )

            # Associate with session if provided
            if session_id:
                session = self._cache_service.get_session(session_id) or {}
                documents = session.get("documents", [])
                documents.append(document_id)
                self._cache_service.update_session(
                    session_id,
                    {"documents": documents},
                )

            return result

        except Exception as e:
            # Update status: failed
            self._cache_service.cache_document_status(
                document_id,
                status="failed",
                metadata={"error": str(e), "filename": filename},
            )
            raise

    def process_from_path(self, file_path: str, session_id: Optional[str] = None) -> dict:
        """Process PDF from local file path.

        Args:
            file_path: Path to the PDF file
            session_id: Optional session ID

        Returns:
            Processing result
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Not a PDF file: {file_path}")

        with open(path, "rb") as f:
            content = f.read()

        return self.process_and_index(content, path.name, session_id)

    def get_document_info(self, document_id: str) -> Optional[dict]:
        """Get information about a processed document.

        Args:
            document_id: Document identifier

        Returns:
            Document info or None
        """
        return self._cache_service.get_document_status(document_id)

    def list_indexed_documents(self) -> list[dict]:
        """List all indexed documents from the vector store.

        Returns:
            List of document metadata
        """
        return self._vector_store.list_documents()

    def delete_document(self, document_id: str) -> bool:
        """Delete a document from storage and vector store.

        Args:
            document_id: Document identifier

        Returns:
            True if deleted successfully
        """
        # Get document info
        doc_info = self._cache_service.get_document_status(document_id)

        if doc_info:
            # Delete from MinIO
            storage_path = doc_info.get("storage_path")
            if storage_path:
                try:
                    self._storage_service.delete_file(storage_path)
                except Exception:
                    pass  # File may not exist

        # Delete from Qdrant (by document_id in metadata)
        # Note: This deletes all chunks with this document_id
        self._vector_store._client.delete(
            collection_name=self._vector_store._collection_name,
            points_selector={
                "filter": {
                    "must": [
                        {"key": "document_id", "match": {"value": document_id}}
                    ]
                }
            },
        )

        # Delete cached status
        self._cache_service.delete(f"doc_status:{document_id}")

        return True

    def reindex_from_storage(self) -> dict:
        """Reindex all documents from MinIO storage.

        Useful for rebuilding the vector index from stored PDFs.

        Returns:
            Reindexing results
        """
        files = self._storage_service.list_files(prefix="documents/")
        results = {"processed": 0, "failed": 0, "errors": []}

        for file_info in files:
            if not file_info["name"].endswith(".pdf"):
                continue

            try:
                content = self._storage_service.download_file(file_info["name"])
                filename = Path(file_info["name"]).name
                self.process_and_index(content, filename)
                results["processed"] += 1
            except Exception as e:
                results["failed"] += 1
                results["errors"].append({
                    "file": file_info["name"],
                    "error": str(e),
                })

        return results

    def get_stats(self) -> dict:
        """Get document processing statistics.

        Returns:
            Stats about storage and indexing
        """
        vector_info = self._vector_store.get_collection_info()
        storage_files = self._storage_service.list_files(prefix="documents/")

        return {
            "vector_store": vector_info,
            "storage": {
                "total_files": len([f for f in storage_files if f["name"].endswith(".pdf")]),
            },
            "cache_healthy": self._cache_service.health_check(),
        }
