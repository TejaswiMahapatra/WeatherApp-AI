"""Unit tests for memory service.

Tests MemoryService and ConversationBuffer.
"""

import pytest
from unittest.mock import patch, MagicMock
from src.services.memory_service import MemoryService, ConversationBuffer


class TestConversationBuffer:
    """Test cases for ConversationBuffer."""

    def test_initialization_default_max(self):
        """Test buffer initializes with default max messages."""
        buffer = ConversationBuffer()
        assert buffer._max_messages == 20
        assert len(buffer) == 0

    def test_initialization_custom_max(self):
        """Test buffer initializes with custom max messages."""
        buffer = ConversationBuffer(max_messages=10)
        assert buffer._max_messages == 10

    def test_add_message(self):
        """Test adding a message to buffer."""
        buffer = ConversationBuffer()
        buffer.add_message("user", "Hello")

        assert len(buffer) == 1
        messages = buffer.get_messages()
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "Hello"

    def test_add_multiple_messages(self):
        """Test adding multiple messages."""
        buffer = ConversationBuffer()
        buffer.add_message("user", "Hello")
        buffer.add_message("assistant", "Hi there!")
        buffer.add_message("user", "How are you?")

        assert len(buffer) == 3

    def test_add_message_trims_when_exceeds_max(self):
        """Test buffer trims old messages when exceeding max."""
        buffer = ConversationBuffer(max_messages=3)

        buffer.add_message("user", "Message 1")
        buffer.add_message("assistant", "Message 2")
        buffer.add_message("user", "Message 3")
        buffer.add_message("assistant", "Message 4")

        assert len(buffer) == 3
        messages = buffer.get_messages()
        assert messages[0]["content"] == "Message 2"  # Message 1 was trimmed

    def test_get_messages_returns_copy(self):
        """Test get_messages returns a copy, not the original list."""
        buffer = ConversationBuffer()
        buffer.add_message("user", "Test")

        messages = buffer.get_messages()
        messages.append({"role": "user", "content": "Modified"})

        assert len(buffer) == 1  # Original unaffected

    def test_get_context_string_empty(self):
        """Test context string for empty buffer."""
        buffer = ConversationBuffer()
        context = buffer.get_context_string()

        assert context == ""

    def test_get_context_string_with_messages(self):
        """Test context string formatting."""
        buffer = ConversationBuffer()
        buffer.add_message("user", "Hello")
        buffer.add_message("assistant", "Hi there!")

        context = buffer.get_context_string()

        assert "Recent conversation:" in context
        assert "User: Hello" in context
        assert "Assistant: Hi there!" in context

    def test_get_context_string_last_n(self):
        """Test context string with last_n limit."""
        buffer = ConversationBuffer()
        buffer.add_message("user", "Message 1")
        buffer.add_message("assistant", "Message 2")
        buffer.add_message("user", "Message 3")
        buffer.add_message("assistant", "Message 4")

        context = buffer.get_context_string(last_n=2)

        assert "Message 1" not in context
        assert "Message 2" not in context
        assert "Message 3" in context
        assert "Message 4" in context

    def test_clear(self):
        """Test clearing the buffer."""
        buffer = ConversationBuffer()
        buffer.add_message("user", "Hello")
        buffer.add_message("assistant", "Hi")

        buffer.clear()

        assert len(buffer) == 0
        assert buffer.get_messages() == []

    def test_len(self):
        """Test __len__ method."""
        buffer = ConversationBuffer()
        assert len(buffer) == 0

        buffer.add_message("user", "Test")
        assert len(buffer) == 1


class TestMemoryService:
    """Test cases for MemoryService."""

    def test_should_skip_memory_greeting(self):
        """Test skip memory for greetings."""
        # Create instance without initializing mem0
        with patch.object(MemoryService, '__new__', lambda cls: object.__new__(cls)):
            service = MemoryService.__new__(MemoryService)
            service._memory = None  # Skip actual initialization

            assert service.should_skip_memory("hello") is True
            assert service.should_skip_memory("Hi there!") is True
            assert service.should_skip_memory("Hey") is True

    def test_should_skip_memory_farewell(self):
        """Test skip memory for farewells."""
        with patch.object(MemoryService, '__new__', lambda cls: object.__new__(cls)):
            service = MemoryService.__new__(MemoryService)
            service._memory = None

            assert service.should_skip_memory("thanks") is True
            assert service.should_skip_memory("Thank you!") is True
            assert service.should_skip_memory("goodbye") is True
            assert service.should_skip_memory("bye") is True

    def test_should_skip_memory_help(self):
        """Test skip memory for help queries."""
        with patch.object(MemoryService, '__new__', lambda cls: object.__new__(cls)):
            service = MemoryService.__new__(MemoryService)
            service._memory = None

            assert service.should_skip_memory("what can you do") is True
            assert service.should_skip_memory("help me") is True

    def test_should_not_skip_memory_normal_query(self):
        """Test don't skip memory for normal queries."""
        with patch.object(MemoryService, '__new__', lambda cls: object.__new__(cls)):
            service = MemoryService.__new__(MemoryService)
            service._memory = None

            assert service.should_skip_memory("What's the weather in London?") is False
            assert service.should_skip_memory("Tell me about the document") is False
            assert service.should_skip_memory("What did we discuss yesterday?") is False

    @patch("src.services.memory_service.Memory")
    @patch("src.services.memory_service.get_settings")
    def test_add_memory(self, mock_settings, mock_memory_class):
        """Test adding memory."""
        mock_settings.return_value.gemini_model = "gemini-2.0-flash"
        mock_settings.return_value.google_api_key = "test-key"
        mock_settings.return_value.gemini_embedding_model = "models/text-embedding-004"
        mock_settings.return_value.qdrant_url = "http://localhost:6333"
        mock_settings.return_value.qdrant_api_key = None

        mock_memory = MagicMock()
        mock_memory.add.return_value = {"id": "mem_123"}
        mock_memory_class.from_config.return_value = mock_memory

        # Reset singleton
        MemoryService._instance = None
        MemoryService._memory = None

        service = MemoryService()
        result = service.add_memory(
            messages=[{"role": "user", "content": "Hello"}],
            user_id="user123"
        )

        mock_memory.add.assert_called_once()
        assert result == {"id": "mem_123"}

    @patch("src.services.memory_service.Memory")
    @patch("src.services.memory_service.get_settings")
    def test_search_memories(self, mock_settings, mock_memory_class):
        """Test searching memories."""
        mock_settings.return_value.gemini_model = "gemini-2.0-flash"
        mock_settings.return_value.google_api_key = "test-key"
        mock_settings.return_value.gemini_embedding_model = "models/text-embedding-004"
        mock_settings.return_value.qdrant_url = "http://localhost:6333"
        mock_settings.return_value.qdrant_api_key = None

        mock_memory = MagicMock()
        mock_memory.search.return_value = {"results": [{"memory": "test memory"}]}
        mock_memory_class.from_config.return_value = mock_memory

        MemoryService._instance = None
        MemoryService._memory = None

        service = MemoryService()
        results = service.search_memories("weather", "user123", limit=5)

        mock_memory.search.assert_called_once_with(
            query="weather",
            user_id="user123",
            limit=5
        )
        assert len(results) == 1

    @patch("src.services.memory_service.Memory")
    @patch("src.services.memory_service.get_settings")
    def test_search_memories_list_result(self, mock_settings, mock_memory_class):
        """Test searching memories when result is a list."""
        mock_settings.return_value.gemini_model = "gemini-2.0-flash"
        mock_settings.return_value.google_api_key = "test-key"
        mock_settings.return_value.gemini_embedding_model = "models/text-embedding-004"
        mock_settings.return_value.qdrant_url = "http://localhost:6333"
        mock_settings.return_value.qdrant_api_key = None

        mock_memory = MagicMock()
        mock_memory.search.return_value = [{"memory": "test memory"}]
        mock_memory_class.from_config.return_value = mock_memory

        MemoryService._instance = None
        MemoryService._memory = None

        service = MemoryService()
        results = service.search_memories("weather", "user123")

        assert results == [{"memory": "test memory"}]

    @patch("src.services.memory_service.Memory")
    @patch("src.services.memory_service.get_settings")
    def test_get_all_memories(self, mock_settings, mock_memory_class):
        """Test getting all memories for user."""
        mock_settings.return_value.gemini_model = "gemini-2.0-flash"
        mock_settings.return_value.google_api_key = "test-key"
        mock_settings.return_value.gemini_embedding_model = "models/text-embedding-004"
        mock_settings.return_value.qdrant_url = "http://localhost:6333"
        mock_settings.return_value.qdrant_api_key = None

        mock_memory = MagicMock()
        mock_memory.get_all.return_value = {"results": [{"memory": "mem1"}, {"memory": "mem2"}]}
        mock_memory_class.from_config.return_value = mock_memory

        MemoryService._instance = None
        MemoryService._memory = None

        service = MemoryService()
        results = service.get_all_memories("user123")

        mock_memory.get_all.assert_called_once_with(user_id="user123")
        assert len(results) == 2

    @patch("src.services.memory_service.Memory")
    @patch("src.services.memory_service.get_settings")
    def test_get_memory(self, mock_settings, mock_memory_class):
        """Test getting specific memory by ID."""
        mock_settings.return_value.gemini_model = "gemini-2.0-flash"
        mock_settings.return_value.google_api_key = "test-key"
        mock_settings.return_value.gemini_embedding_model = "models/text-embedding-004"
        mock_settings.return_value.qdrant_url = "http://localhost:6333"
        mock_settings.return_value.qdrant_api_key = None

        mock_memory = MagicMock()
        mock_memory.get.return_value = {"id": "mem123", "memory": "test"}
        mock_memory_class.from_config.return_value = mock_memory

        MemoryService._instance = None
        MemoryService._memory = None

        service = MemoryService()
        result = service.get_memory("mem123")

        mock_memory.get.assert_called_once_with(memory_id="mem123")
        assert result["id"] == "mem123"

    @patch("src.services.memory_service.Memory")
    @patch("src.services.memory_service.get_settings")
    def test_delete_memory(self, mock_settings, mock_memory_class):
        """Test deleting specific memory."""
        mock_settings.return_value.gemini_model = "gemini-2.0-flash"
        mock_settings.return_value.google_api_key = "test-key"
        mock_settings.return_value.gemini_embedding_model = "models/text-embedding-004"
        mock_settings.return_value.qdrant_url = "http://localhost:6333"
        mock_settings.return_value.qdrant_api_key = None

        mock_memory = MagicMock()
        mock_memory_class.from_config.return_value = mock_memory

        MemoryService._instance = None
        MemoryService._memory = None

        service = MemoryService()
        result = service.delete_memory("mem123")

        mock_memory.delete.assert_called_once_with(memory_id="mem123")
        assert result is True

    @patch("src.services.memory_service.Memory")
    @patch("src.services.memory_service.get_settings")
    def test_delete_all_memories(self, mock_settings, mock_memory_class):
        """Test deleting all memories for user."""
        mock_settings.return_value.gemini_model = "gemini-2.0-flash"
        mock_settings.return_value.google_api_key = "test-key"
        mock_settings.return_value.gemini_embedding_model = "models/text-embedding-004"
        mock_settings.return_value.qdrant_url = "http://localhost:6333"
        mock_settings.return_value.qdrant_api_key = None

        mock_memory = MagicMock()
        mock_memory_class.from_config.return_value = mock_memory

        MemoryService._instance = None
        MemoryService._memory = None

        service = MemoryService()
        result = service.delete_all_memories("user123")

        mock_memory.delete_all.assert_called_once_with(user_id="user123")
        assert result is True

    @patch("src.services.memory_service.Memory")
    @patch("src.services.memory_service.get_settings")
    def test_format_memories_for_context_skip_simple(self, mock_settings, mock_memory_class):
        """Test format_memories skips simple queries."""
        mock_settings.return_value.gemini_model = "gemini-2.0-flash"
        mock_settings.return_value.google_api_key = "test-key"
        mock_settings.return_value.gemini_embedding_model = "models/text-embedding-004"
        mock_settings.return_value.qdrant_url = "http://localhost:6333"
        mock_settings.return_value.qdrant_api_key = None

        mock_memory = MagicMock()
        mock_memory_class.from_config.return_value = mock_memory

        MemoryService._instance = None
        MemoryService._memory = None

        service = MemoryService()
        result = service.format_memories_for_context("hello", "user123")

        assert result == ""
        mock_memory.search.assert_not_called()

    @patch("src.services.memory_service.Memory")
    @patch("src.services.memory_service.get_settings")
    def test_format_memories_for_context_no_user(self, mock_settings, mock_memory_class):
        """Test format_memories returns empty for no user."""
        mock_settings.return_value.gemini_model = "gemini-2.0-flash"
        mock_settings.return_value.google_api_key = "test-key"
        mock_settings.return_value.gemini_embedding_model = "models/text-embedding-004"
        mock_settings.return_value.qdrant_url = "http://localhost:6333"
        mock_settings.return_value.qdrant_api_key = None

        mock_memory = MagicMock()
        mock_memory_class.from_config.return_value = mock_memory

        MemoryService._instance = None
        MemoryService._memory = None

        service = MemoryService()
        result = service.format_memories_for_context("weather query", "")

        assert result == ""

    @patch("src.services.memory_service.Memory")
    @patch("src.services.memory_service.get_settings")
    def test_format_memories_for_context_no_memories(self, mock_settings, mock_memory_class):
        """Test format_memories returns empty when no memories found."""
        mock_settings.return_value.gemini_model = "gemini-2.0-flash"
        mock_settings.return_value.google_api_key = "test-key"
        mock_settings.return_value.gemini_embedding_model = "models/text-embedding-004"
        mock_settings.return_value.qdrant_url = "http://localhost:6333"
        mock_settings.return_value.qdrant_api_key = None

        mock_memory = MagicMock()
        mock_memory.search.return_value = {"results": []}
        mock_memory_class.from_config.return_value = mock_memory

        MemoryService._instance = None
        MemoryService._memory = None

        service = MemoryService()
        result = service.format_memories_for_context("weather query", "user123")

        assert result == ""

    @patch("src.services.memory_service.Memory")
    @patch("src.services.memory_service.get_settings")
    def test_format_memories_for_context_with_memories(self, mock_settings, mock_memory_class):
        """Test format_memories formats found memories."""
        mock_settings.return_value.gemini_model = "gemini-2.0-flash"
        mock_settings.return_value.google_api_key = "test-key"
        mock_settings.return_value.gemini_embedding_model = "models/text-embedding-004"
        mock_settings.return_value.qdrant_url = "http://localhost:6333"
        mock_settings.return_value.qdrant_api_key = None

        mock_memory = MagicMock()
        mock_memory.search.return_value = {
            "results": [
                {"memory": "User asked about London weather"},
                {"memory": "User prefers Celsius"}
            ]
        }
        mock_memory_class.from_config.return_value = mock_memory

        MemoryService._instance = None
        MemoryService._memory = None

        service = MemoryService()
        result = service.format_memories_for_context("weather in London", "user123")

        assert "Relevant context from previous conversations:" in result
        assert "1. User asked about London weather" in result
        assert "2. User prefers Celsius" in result
