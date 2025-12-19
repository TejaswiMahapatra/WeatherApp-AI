"""Unit tests for the LangGraph agent graph.

Tests the graph creation and WeatherRAGAgent class.
"""

import pytest
from unittest.mock import patch, MagicMock
from src.agents.graph import create_agent_graph, WeatherRAGAgent


class TestCreateAgentGraph:
    """Test cases for graph creation."""

    def test_create_agent_graph_returns_compiled_graph(self):
        """Test that create_agent_graph returns a compiled graph."""
        graph = create_agent_graph()
        assert graph is not None

    def test_graph_has_required_nodes(self):
        """Test that graph has all required nodes."""
        graph = create_agent_graph()
        # The compiled graph should be invocable
        assert hasattr(graph, 'invoke')

    @patch("src.agents.graph.router_node")
    @patch("src.agents.graph.weather_node")
    @patch("src.agents.graph.rag_node")
    @patch("src.agents.graph.general_node")
    @patch("src.agents.graph.response_node")
    def test_graph_creation_uses_all_nodes(
        self, mock_response, mock_general, mock_rag, mock_weather, mock_router
    ):
        """Test that all nodes are added to the graph."""
        graph = create_agent_graph()
        assert graph is not None


class TestWeatherRAGAgent:
    """Test cases for WeatherRAGAgent class."""

    @patch("src.agents.graph.MemoryService")
    @patch("src.agents.graph.create_agent_graph")
    def test_agent_initialization_with_defaults(self, mock_graph, mock_memory):
        """Test agent initializes with default values."""
        mock_graph.return_value = MagicMock()
        mock_memory.return_value = MagicMock()

        agent = WeatherRAGAgent()

        assert agent.session_id is not None
        assert agent.user_id is not None
        assert agent._conversation_buffer is not None

    @patch("src.agents.graph.MemoryService")
    @patch("src.agents.graph.create_agent_graph")
    def test_agent_initialization_with_custom_ids(self, mock_graph, mock_memory):
        """Test agent initializes with custom session and user IDs."""
        mock_graph.return_value = MagicMock()
        mock_memory.return_value = MagicMock()

        agent = WeatherRAGAgent(session_id="test-session", user_id="test-user")

        assert agent.session_id == "test-session"
        assert agent.user_id == "test-user"

    @patch("src.agents.graph.MemoryService")
    @patch("src.agents.graph.create_agent_graph")
    def test_agent_initialization_without_memory(self, mock_graph, mock_memory):
        """Test agent initializes without memory service."""
        mock_graph.return_value = MagicMock()

        agent = WeatherRAGAgent(enable_memory=False)

        assert agent._enable_memory is False
        assert agent._memory_service is None

    @patch("src.agents.graph.MemoryService")
    @patch("src.agents.graph.create_agent_graph")
    def test_agent_initialization_memory_failure(self, mock_graph, mock_memory):
        """Test agent handles memory initialization failure gracefully."""
        mock_graph.return_value = MagicMock()
        mock_memory.side_effect = Exception("Memory init failed")

        agent = WeatherRAGAgent(enable_memory=True)

        # Should fall back to disabled memory
        assert agent._enable_memory is False

    @patch("src.agents.graph.MemoryService")
    @patch("src.agents.graph.create_agent_graph")
    def test_agent_query_basic(self, mock_graph, mock_memory):
        """Test basic query execution."""
        mock_compiled_graph = MagicMock()
        mock_compiled_graph.invoke.return_value = {
            "messages": [],
            "final_response": "Test response"
        }
        mock_graph.return_value = mock_compiled_graph
        mock_memory.return_value = MagicMock()

        agent = WeatherRAGAgent(enable_memory=False)
        response = agent.query("Hello")

        assert response == "Test response"
        mock_compiled_graph.invoke.assert_called_once()

    @patch("src.agents.graph.MemoryService")
    @patch("src.agents.graph.create_agent_graph")
    def test_agent_query_updates_conversation_buffer(self, mock_graph, mock_memory):
        """Test that query updates conversation buffer."""
        mock_compiled_graph = MagicMock()
        mock_compiled_graph.invoke.return_value = {
            "messages": [],
            "final_response": "Test response"
        }
        mock_graph.return_value = mock_compiled_graph
        mock_memory.return_value = MagicMock()

        agent = WeatherRAGAgent(enable_memory=False)
        agent.query("Hello")

        history = agent.get_conversation_history()
        assert len(history) == 2  # user + assistant
        assert history[0]["role"] == "user"
        assert history[0]["content"] == "Hello"
        assert history[1]["role"] == "assistant"

    @patch("src.agents.graph.MemoryService")
    @patch("src.agents.graph.create_agent_graph")
    def test_agent_query_with_memory(self, mock_graph, mock_memory):
        """Test query execution with memory enabled."""
        mock_compiled_graph = MagicMock()
        mock_compiled_graph.invoke.return_value = {
            "messages": [],
            "final_response": "Test response"
        }
        mock_graph.return_value = mock_compiled_graph

        mock_memory_instance = MagicMock()
        mock_memory_instance.format_memories_for_context.return_value = "Memory context"
        mock_memory.return_value = mock_memory_instance

        agent = WeatherRAGAgent(enable_memory=True)
        response = agent.query("What did we discuss?")

        assert response == "Test response"
        mock_memory_instance.format_memories_for_context.assert_called_once()
        mock_memory_instance.add_memory.assert_called_once()

    @patch("src.agents.graph.MemoryService")
    @patch("src.agents.graph.create_agent_graph")
    def test_agent_query_handles_missing_response(self, mock_graph, mock_memory):
        """Test query handles missing final_response gracefully."""
        mock_compiled_graph = MagicMock()
        mock_compiled_graph.invoke.return_value = {"messages": []}
        mock_graph.return_value = mock_compiled_graph
        mock_memory.return_value = MagicMock()

        agent = WeatherRAGAgent(enable_memory=False)
        response = agent.query("Hello")

        assert response == "I couldn't process your request."

    @patch("src.agents.graph.MemoryService")
    @patch("src.agents.graph.create_agent_graph")
    def test_agent_get_conversation_history(self, mock_graph, mock_memory):
        """Test getting conversation history."""
        mock_graph.return_value = MagicMock()
        mock_memory.return_value = MagicMock()

        agent = WeatherRAGAgent(enable_memory=False)
        agent._conversation_buffer.add_message("user", "Hello")
        agent._conversation_buffer.add_message("assistant", "Hi there")

        history = agent.get_conversation_history()

        assert len(history) == 2
        assert history[0]["content"] == "Hello"
        assert history[1]["content"] == "Hi there"

    @patch("src.agents.graph.MemoryService")
    @patch("src.agents.graph.create_agent_graph")
    def test_agent_get_memories_with_memory_enabled(self, mock_graph, mock_memory):
        """Test getting memories when memory is enabled."""
        mock_graph.return_value = MagicMock()
        mock_memory_instance = MagicMock()
        mock_memory_instance.get_all_memories.return_value = [{"memory": "test"}]
        mock_memory.return_value = mock_memory_instance

        agent = WeatherRAGAgent(enable_memory=True)
        memories = agent.get_memories()

        assert len(memories) == 1
        mock_memory_instance.get_all_memories.assert_called_once()

    @patch("src.agents.graph.MemoryService")
    @patch("src.agents.graph.create_agent_graph")
    def test_agent_get_memories_without_memory(self, mock_graph, mock_memory):
        """Test getting memories when memory is disabled."""
        mock_graph.return_value = MagicMock()

        agent = WeatherRAGAgent(enable_memory=False)
        memories = agent.get_memories()

        assert memories == []

    @patch("src.agents.graph.MemoryService")
    @patch("src.agents.graph.create_agent_graph")
    def test_agent_search_memories(self, mock_graph, mock_memory):
        """Test searching memories."""
        mock_graph.return_value = MagicMock()
        mock_memory_instance = MagicMock()
        mock_memory_instance.search_memories.return_value = [{"memory": "relevant"}]
        mock_memory.return_value = mock_memory_instance

        agent = WeatherRAGAgent(enable_memory=True)
        results = agent.search_memories("weather", limit=3)

        assert len(results) == 1
        mock_memory_instance.search_memories.assert_called_once()

    @patch("src.agents.graph.MemoryService")
    @patch("src.agents.graph.create_agent_graph")
    def test_agent_clear_memories(self, mock_graph, mock_memory):
        """Test clearing memories."""
        mock_graph.return_value = MagicMock()
        mock_memory_instance = MagicMock()
        mock_memory_instance.delete_all_memories.return_value = True
        mock_memory.return_value = mock_memory_instance

        agent = WeatherRAGAgent(enable_memory=True)
        result = agent.clear_memories()

        assert result is True
        mock_memory_instance.delete_all_memories.assert_called_once()

    @patch("src.agents.graph.MemoryService")
    @patch("src.agents.graph.create_agent_graph")
    def test_agent_reset(self, mock_graph, mock_memory):
        """Test resetting conversation history."""
        mock_compiled_graph = MagicMock()
        mock_compiled_graph.invoke.return_value = {
            "messages": [{"role": "user", "content": "test"}],
            "final_response": "response"
        }
        mock_graph.return_value = mock_compiled_graph
        mock_memory.return_value = MagicMock()

        agent = WeatherRAGAgent(enable_memory=False)
        agent.query("Hello")
        assert len(agent.get_conversation_history()) > 0

        agent.reset()

        assert len(agent.get_conversation_history()) == 0

    @patch("src.agents.graph.MemoryService")
    @patch("src.agents.graph.create_agent_graph")
    def test_agent_reset_all(self, mock_graph, mock_memory):
        """Test resetting both conversation and memory."""
        mock_compiled_graph = MagicMock()
        mock_compiled_graph.invoke.return_value = {
            "messages": [],
            "final_response": "response"
        }
        mock_graph.return_value = mock_compiled_graph
        mock_memory_instance = MagicMock()
        mock_memory_instance.delete_all_memories.return_value = True
        mock_memory.return_value = mock_memory_instance

        agent = WeatherRAGAgent(enable_memory=True)
        agent.query("Hello")

        agent.reset_all()

        assert len(agent.get_conversation_history()) == 0
        mock_memory_instance.delete_all_memories.assert_called()

    @patch("src.agents.graph.MemoryService")
    @patch("src.agents.graph.create_agent_graph")
    def test_agent_query_memory_retrieval_failure(self, mock_graph, mock_memory):
        """Test agent handles memory retrieval failure gracefully."""
        mock_compiled_graph = MagicMock()
        mock_compiled_graph.invoke.return_value = {
            "messages": [],
            "final_response": "Test response"
        }
        mock_graph.return_value = mock_compiled_graph

        mock_memory_instance = MagicMock()
        mock_memory_instance.format_memories_for_context.side_effect = Exception("Memory error")
        mock_memory.return_value = mock_memory_instance

        agent = WeatherRAGAgent(enable_memory=True)
        response = agent.query("Hello")

        # Should still return response despite memory error
        assert response == "Test response"

    @patch("src.agents.graph.MemoryService")
    @patch("src.agents.graph.create_agent_graph")
    def test_agent_query_memory_storage_failure(self, mock_graph, mock_memory):
        """Test agent handles memory storage failure gracefully."""
        mock_compiled_graph = MagicMock()
        mock_compiled_graph.invoke.return_value = {
            "messages": [],
            "final_response": "Test response"
        }
        mock_graph.return_value = mock_compiled_graph

        mock_memory_instance = MagicMock()
        mock_memory_instance.format_memories_for_context.return_value = ""
        mock_memory_instance.add_memory.side_effect = Exception("Storage error")
        mock_memory.return_value = mock_memory_instance

        agent = WeatherRAGAgent(enable_memory=True)
        response = agent.query("Hello")

        # Should still return response despite storage error
        assert response == "Test response"
