"""Vector store service using Qdrant."""

from datetime import datetime
from typing import Any, Optional
from uuid import uuid4
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from src.config import get_settings


class VectorStoreService:
    """Service for managing vector storage using Qdrant."""

    _instance: Optional["VectorStoreService"] = None
    _client: Optional[QdrantClient] = None

    def __new__(cls) -> "VectorStoreService":
        """Singleton pattern for vector store service."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        """Initialize Qdrant client and ensure collection exists."""
        if self._client is None:
            settings = get_settings()
            self._client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key if settings.qdrant_api_key else None,
            )
            self._collection_name = settings.qdrant_collection_name
            self._ensure_collection_exists()

    def _ensure_collection_exists(self) -> None:
        """Create collection if it doesn't exist."""
        settings = get_settings()
        collections = self._client.get_collections().collections
        collection_names = [c.name for c in collections]

        if self._collection_name not in collection_names:
            self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=VectorParams(
                    size=settings.embedding_dimension,
                    distance=Distance.COSINE,
                ),
            )

    def add_documents(
        self,
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: Optional[list[dict[str, Any]]] = None,
    ) -> list[str]:
        """Add documents with embeddings to the vector store.

        Args:
            texts: List of document texts
            embeddings: List of embedding vectors
            metadatas: Optional list of metadata dicts for each document

        Returns:
            List of generated document IDs
        """
        if metadatas is None:
            metadatas = [{}] * len(texts)

        points = []
        ids = []

        for text, embedding, metadata in zip(texts, embeddings, metadatas):
            point_id = str(uuid4())
            ids.append(point_id)

            payload = {
                "content": text,
                "created_at": datetime.utcnow().isoformat(),
                **metadata,
            }

            points.append(
                PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload,
                )
            )

        self._client.upsert(
            collection_name=self._collection_name,
            points=points,
        )

        return ids

    def semantic_search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        filter_conditions: Optional[dict] = None,
    ) -> list[dict[str, Any]]:
        """Perform semantic search using query embedding.

        Args:
            query_embedding: The query vector
            top_k: Number of results to return
            score_threshold: Minimum similarity score threshold
            filter_conditions: Optional Qdrant filter conditions

        Returns:
            List of search results with content, score, and metadata
        """
        # Build query filter if provided
        query_filter = None
        if filter_conditions:
            query_filter = models.Filter(**filter_conditions)

        # Use query_points for newer qdrant-client (1.x)
        results = self._client.query_points(
            collection_name=self._collection_name,
            query=query_embedding,
            limit=top_k,
            with_payload=True,
            score_threshold=score_threshold,
            query_filter=query_filter,
        )

        return [
            {
                "id": str(hit.id),
                "content": hit.payload.get("content", ""),
                "score": hit.score,
                "source": hit.payload.get("source", "Unknown"),
                "page": hit.payload.get("page", "N/A"),
                **{k: v for k, v in hit.payload.items() if k not in ["content", "source", "page"]},
            }
            for hit in results.points
        ]

    def list_documents(self) -> list[dict[str, Any]]:
        """List all unique documents in the collection.

        Returns:
            List of document metadata with chunk counts
        """
        # Scroll through all points to get unique documents
        documents: dict[str, dict] = {}

        offset = None
        while True:
            results, offset = self._client.scroll(
                collection_name=self._collection_name,
                limit=100,
                offset=offset,
                with_payload=True,
            )

            for point in results:
                source = point.payload.get("source", "Unknown")
                if source not in documents:
                    documents[source] = {
                        "name": source,
                        "chunk_count": 0,
                        "uploaded_at": point.payload.get("created_at", "Unknown"),
                    }
                documents[source]["chunk_count"] += 1

            if offset is None:
                break

        return list(documents.values())

    def delete_document(self, source: str) -> bool:
        """Delete all chunks for a specific document.

        Args:
            source: The source/filename to delete

        Returns:
            True if deletion was successful
        """
        self._client.delete(
            collection_name=self._collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="source",
                            match=models.MatchValue(value=source),
                        )
                    ]
                )
            ),
        )
        return True

    def delete_all(self) -> bool:
        """Delete all points from the collection.

        Returns:
            True if deletion was successful
        """
        # Recreate the collection to clear all data
        settings = get_settings()
        self._client.delete_collection(self._collection_name)
        self._client.create_collection(
            collection_name=self._collection_name,
            vectors_config=VectorParams(
                size=settings.embedding_dimension,
                distance=Distance.COSINE,
            ),
        )
        return True

    def get_collection_info(self) -> dict[str, Any]:
        """Get information about the collection.

        Returns:
            Collection statistics and configuration
        """
        info = self._client.get_collection(self._collection_name)
        return {
            "name": self._collection_name,
            "vectors_count": info.vectors_count,
            "points_count": info.points_count,
            "status": info.status,
        }
