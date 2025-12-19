"""Memory service using mem0 for conversation context and long-term memory."""

from typing import Optional
from mem0 import Memory
from src.config import get_settings


class MemoryService:
    """Service for managing conversation memory using mem0.

    Provides:
    - Short-term conversation context within a session
    - Long-term memory across sessions for user preferences
    - Semantic memory search for relevant past interactions
    """

    _instance: Optional["MemoryService"] = None
    _memory: Optional[Memory] = None

    def __new__(cls) -> "MemoryService":
        """Singleton pattern for memory service."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        """Initialize memory service with mem0."""
        if self._memory is None:
            settings = get_settings()

            # Configure mem0 with Qdrant as vector store and Gemini as LLM
            # mem0 uses "gemini" as the provider name
            config = {
                "llm": {
                    "provider": "gemini",
                    "config": {
                        "model": settings.gemini_model,
                        "api_key": settings.google_api_key,
                        "temperature": 0.1,
                    }
                },
                "embedder": {
                    "provider": "gemini",
                    "config": {
                        "model": settings.gemini_embedding_model,
                        "api_key": settings.google_api_key,
                        "embedding_dims": settings.embedding_dimension,  # 768 for Gemini
                    }
                },
                "vector_store": {
                    "provider": "qdrant",
                    "config": {
                        "collection_name": "memories",
                        "url": settings.qdrant_url,
                        "api_key": settings.qdrant_api_key or None,
                        "embedding_model_dims": settings.embedding_dimension,  # 768 for Gemini
                    }
                },
                "version": "v1.1",
            }

            self._memory = Memory.from_config(config)

    def add_memory(
        self,
        messages: list[dict],
        user_id: str,
        session_id: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> dict:
        """Add conversation messages to memory.

        Args:
            messages: List of message dicts with 'role' and 'content'
            user_id: Unique user identifier
            session_id: Optional session identifier for grouping
            metadata: Optional metadata to attach

        Returns:
            Memory addition result
        """
        return self._memory.add(
            messages=messages,
            user_id=user_id,
            metadata=metadata or {"session_id": session_id} if session_id else None,
        )

    def search_memories(
        self,
        query: str,
        user_id: str,
        limit: int = 5,
    ) -> list[dict]:
        """Search for relevant memories based on query.

        Args:
            query: Search query
            user_id: User identifier
            limit: Maximum number of results

        Returns:
            List of relevant memories
        """
        results = self._memory.search(
            query=query,
            user_id=user_id,
            limit=limit,
        )
        return results.get("results", []) if isinstance(results, dict) else results

    def get_all_memories(self, user_id: str) -> list[dict]:
        """Get all memories for a user.

        Args:
            user_id: User identifier

        Returns:
            List of all memories
        """
        results = self._memory.get_all(user_id=user_id)
        return results.get("results", []) if isinstance(results, dict) else results

    def get_memory(self, memory_id: str) -> Optional[dict]:
        """Get a specific memory by ID.

        Args:
            memory_id: Memory identifier

        Returns:
            Memory dict or None
        """
        return self._memory.get(memory_id=memory_id)

    def delete_memory(self, memory_id: str) -> bool:
        """Delete a specific memory.

        Args:
            memory_id: Memory identifier

        Returns:
            True if deleted
        """
        self._memory.delete(memory_id=memory_id)
        return True

    def delete_all_memories(self, user_id: str) -> bool:
        """Delete all memories for a user.

        Args:
            user_id: User identifier

        Returns:
            True if deleted
        """
        self._memory.delete_all(user_id=user_id)
        return True

    # Query patterns that don't benefit from memory context (latency optimization)
    _SKIP_MEMORY_PATTERNS = [
        "hello", "hi", "hey", "what can you do", "help",
        "thanks", "thank you", "bye", "goodbye",
    ]

    def should_skip_memory(self, query: str) -> bool:
        """Determine if memory retrieval should be skipped for latency.

        Simple greetings and farewells don't benefit from memory context.

        Args:
            query: The user query

        Returns:
            True if memory retrieval should be skipped
        """
        query_lower = query.lower().strip()
        return any(pattern in query_lower for pattern in self._SKIP_MEMORY_PATTERNS)

    def format_memories_for_context(
        self,
        query: str,
        user_id: str,
        limit: int = 3,
    ) -> str:
        """Format relevant memories as context string for LLM.

        Optimizations:
        - Skips memory retrieval for simple queries (greetings, etc.)
        - Returns early if no user_id provided

        Args:
            query: Current query to find relevant memories
            user_id: User identifier
            limit: Maximum memories to include

        Returns:
            Formatted context string
        """
        # Optimization: Skip memory for simple queries
        if self.should_skip_memory(query):
            return ""

        if not user_id:
            return ""

        memories = self.search_memories(query, user_id, limit)

        if not memories:
            return ""

        context_parts = ["Relevant context from previous conversations:"]
        for i, mem in enumerate(memories, 1):
            memory_text = mem.get("memory", "") if isinstance(mem, dict) else str(mem)
            context_parts.append(f"{i}. {memory_text}")

        return "\n".join(context_parts)


class ConversationBuffer:
    """In-memory conversation buffer for current session context.

    This provides immediate context without hitting the vector store,
    complementing mem0's long-term memory.
    """

    def __init__(self, max_messages: int = 20):
        """Initialize conversation buffer.

        Args:
            max_messages: Maximum messages to keep in buffer
        """
        self._messages: list[dict] = []
        self._max_messages = max_messages

    def add_message(self, role: str, content: str) -> None:
        """Add a message to the buffer.

        Args:
            role: Message role (user/assistant)
            content: Message content
        """
        self._messages.append({"role": role, "content": content})

        # Trim if exceeds max
        if len(self._messages) > self._max_messages:
            self._messages = self._messages[-self._max_messages:]

    def get_messages(self) -> list[dict]:
        """Get all messages in buffer."""
        return self._messages.copy()

    def get_context_string(self, last_n: int = 5) -> str:
        """Get recent messages as context string.

        Args:
            last_n: Number of recent messages to include

        Returns:
            Formatted conversation context
        """
        recent = self._messages[-last_n:] if len(self._messages) > last_n else self._messages

        if not recent:
            return ""

        parts = ["Recent conversation:"]
        for msg in recent:
            role = "User" if msg["role"] == "user" else "Assistant"
            parts.append(f"{role}: {msg['content']}")

        return "\n".join(parts)

    def clear(self) -> None:
        """Clear the conversation buffer."""
        self._messages = []

    def __len__(self) -> int:
        return len(self._messages)
