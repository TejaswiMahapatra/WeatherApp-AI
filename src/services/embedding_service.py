"""Embedding service using Google Gemini embeddings."""

from typing import Optional
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from src.config import get_settings


class EmbeddingService:
    """Service for generating embeddings using Google Gemini."""

    _instance: Optional["EmbeddingService"] = None
    _embeddings: Optional[GoogleGenerativeAIEmbeddings] = None

    def __new__(cls) -> "EmbeddingService":
        """Singleton pattern for embedding service."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        """Initialize embedding service with Google Gemini."""
        if self._embeddings is None:
            settings = get_settings()
            self._embeddings = GoogleGenerativeAIEmbeddings(
                model=settings.gemini_embedding_model,
                google_api_key=settings.google_api_key,
            )

    @property
    def embeddings(self) -> GoogleGenerativeAIEmbeddings:
        """Get the embeddings model."""
        return self._embeddings

    def embed_query(self, text: str) -> list[float]:
        """Generate embedding for a single query text.

        Args:
            text: The text to embed

        Returns:
            List of floats representing the embedding vector
        """
        return self._embeddings.embed_query(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple documents.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        return self._embeddings.embed_documents(texts)

    @property
    def dimension(self) -> int:
        """Get the embedding dimension."""
        settings = get_settings()
        return settings.embedding_dimension
