"""Unit tests for LangGraph agent nodes.

Tests LLM processing and decision-making within nodes.
"""

import pytest
from unittest.mock import patch, MagicMock
from src.agents.nodes import (
    router_node,
    weather_node,
    rag_node,
    general_node,
    response_node,
    route_by_query_type,
    get_llm,
    get_llm_with_tools,
    _get_comparison_cities,
    _extract_city_from_query,
    INDIA_MAJOR_CITIES,
)
from src.agents.state import AgentState


class TestRouterNode:
    """Test cases for the router/classifier node."""

    @patch("src.agents.nodes.get_llm")
    def test_router_classifies_weather_query(self, mock_get_llm):
        """Test router correctly classifies weather queries."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "weather"
        mock_llm.invoke.return_value = mock_response
        mock_get_llm.return_value = mock_llm

        state: AgentState = {
            "messages": [],
            "query_type": "unknown",
            "current_query": "What's the weather in Tokyo?",
            "tool_results": "",
            "final_response": "",
            "session_id": "test-session",
        }

        result = router_node(state)

        assert result["query_type"] == "weather"

    @patch("src.agents.nodes.get_llm")
    def test_router_classifies_document_query(self, mock_get_llm):
        """Test router correctly classifies document queries."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "document"
        mock_llm.invoke.return_value = mock_response
        mock_get_llm.return_value = mock_llm

        state: AgentState = {
            "messages": [],
            "query_type": "unknown",
            "current_query": "What does the PDF say about contracts?",
            "tool_results": "",
            "final_response": "",
            "session_id": "test-session",
        }

        result = router_node(state)

        assert result["query_type"] == "document"

    @patch("src.agents.nodes.get_llm")
    def test_router_classifies_general_query(self, mock_get_llm):
        """Test router correctly classifies general queries."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "general"
        mock_llm.invoke.return_value = mock_response
        mock_get_llm.return_value = mock_llm

        state: AgentState = {
            "messages": [],
            "query_type": "unknown",
            "current_query": "Hello, how are you?",
            "tool_results": "",
            "final_response": "",
            "session_id": "test-session",
        }

        result = router_node(state)

        assert result["query_type"] == "general"

    @patch("src.agents.nodes.get_llm")
    def test_router_defaults_to_general(self, mock_get_llm):
        """Test router defaults to general for invalid classification."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "invalid_category"
        mock_llm.invoke.return_value = mock_response
        mock_get_llm.return_value = mock_llm

        state: AgentState = {
            "messages": [],
            "query_type": "unknown",
            "current_query": "Random query",
            "tool_results": "",
            "final_response": "",
            "session_id": "test-session",
        }

        result = router_node(state)

        assert result["query_type"] == "general"


class TestWeatherNode:
    """Test cases for the weather handler node."""

    @patch("src.agents.nodes.get_weather")
    @patch("src.agents.nodes.get_llm")
    def test_weather_node_extracts_city(self, mock_get_llm, mock_weather_tool):
        """Test weather node extracts city from query."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "city: Paris\ncountry: FR"
        mock_llm.invoke.return_value = mock_response
        mock_get_llm.return_value = mock_llm

        mock_weather_tool.invoke.return_value = "Weather data for Paris"

        state: AgentState = {
            "messages": [],
            "query_type": "weather",
            "current_query": "What's the weather in Paris, France?",
            "tool_results": "",
            "final_response": "",
            "session_id": "test-session",
        }

        result = weather_node(state)

        assert "Paris" in str(mock_weather_tool.invoke.call_args)
        assert result["tool_results"] == "Weather data for Paris"

    @patch("src.agents.nodes.get_weather")
    @patch("src.agents.nodes.get_llm")
    def test_weather_node_default_city(self, mock_get_llm, mock_weather_tool):
        """Test weather node uses default city if extraction fails."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "invalid response"
        mock_llm.invoke.return_value = mock_response
        mock_get_llm.return_value = mock_llm

        mock_weather_tool.invoke.return_value = "Weather data for London"

        state: AgentState = {
            "messages": [],
            "query_type": "weather",
            "current_query": "What's the weather?",
            "tool_results": "",
            "final_response": "",
            "session_id": "test-session",
        }

        result = weather_node(state)

        # Should default to London
        assert result["tool_results"] == "Weather data for London"


class TestRAGNode:
    """Test cases for the RAG handler node."""

    @patch("src.agents.nodes.search_documents")
    def test_rag_node_searches_documents(self, mock_search):
        """Test RAG node performs document search."""
        mock_search.invoke.return_value = "Found relevant documents"

        state: AgentState = {
            "messages": [],
            "query_type": "document",
            "current_query": "What are the contract terms?",
            "tool_results": "",
            "final_response": "",
            "session_id": "test-session",
        }

        result = rag_node(state)

        mock_search.invoke.assert_called_once()
        assert result["tool_results"] == "Found relevant documents"

    @patch("src.agents.nodes.list_uploaded_documents")
    def test_rag_node_lists_documents(self, mock_list):
        """Test RAG node lists documents when asked."""
        mock_list.invoke.return_value = "Document list"

        state: AgentState = {
            "messages": [],
            "query_type": "document",
            "current_query": "What documents are available?",
            "tool_results": "",
            "final_response": "",
            "session_id": "test-session",
        }

        result = rag_node(state)

        mock_list.invoke.assert_called_once()
        assert result["tool_results"] == "Document list"


class TestGeneralNode:
    """Test cases for the general handler node."""

    def test_general_node_returns_empty_results(self):
        """Test general node returns empty tool results."""
        state: AgentState = {
            "messages": [],
            "query_type": "general",
            "current_query": "Hello!",
            "tool_results": "should be cleared",
            "final_response": "",
            "session_id": "test-session",
        }

        result = general_node(state)

        assert result["tool_results"] == ""


class TestResponseNode:
    """Test cases for the response generation node."""

    @patch("src.agents.nodes.get_llm")
    def test_response_node_weather(self, mock_get_llm):
        """Test response generation for weather queries."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "It's sunny in Paris!"
        mock_llm.invoke.return_value = mock_response
        mock_get_llm.return_value = mock_llm

        state: AgentState = {
            "messages": [],
            "query_type": "weather",
            "current_query": "Weather in Paris?",
            "tool_results": "Temperature: 20°C, Sunny",
            "final_response": "",
            "session_id": "test-session",
        }

        result = response_node(state)

        assert result["final_response"] == "It's sunny in Paris!"

    @patch("src.agents.nodes.get_llm")
    def test_response_node_document(self, mock_get_llm):
        """Test response generation for document queries."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Based on the document..."
        mock_llm.invoke.return_value = mock_response
        mock_get_llm.return_value = mock_llm

        state: AgentState = {
            "messages": [],
            "query_type": "document",
            "current_query": "Summarize the contract",
            "tool_results": "Contract content here...",
            "final_response": "",
            "session_id": "test-session",
        }

        result = response_node(state)

        assert "Based on the document" in result["final_response"]


class TestRouteByQueryType:
    """Test cases for the routing function."""

    def test_route_weather(self):
        """Test routing to weather node."""
        state = {"query_type": "weather"}
        result = route_by_query_type(state)
        assert result == "weather_node"

    def test_route_document(self):
        """Test routing to RAG node."""
        state = {"query_type": "document"}
        result = route_by_query_type(state)
        assert result == "rag_node"

    def test_route_general(self):
        """Test routing to general node."""
        state = {"query_type": "general"}
        result = route_by_query_type(state)
        assert result == "general_node"

    def test_route_default(self):
        """Test default routing to general node."""
        state = {"query_type": "unknown"}
        result = route_by_query_type(state)
        assert result == "general_node"

    def test_route_missing_type(self):
        """Test routing with missing query_type."""
        state = {}
        result = route_by_query_type(state)
        assert result == "general_node"


class TestGetLLM:
    """Test cases for LLM factory functions."""

    @patch("src.agents.nodes.get_settings")
    @patch("src.agents.nodes.ChatGoogleGenerativeAI")
    def test_get_llm_creates_instance(self, mock_chat_class, mock_settings):
        """Test get_llm creates LLM instance."""
        mock_settings.return_value.gemini_model = "gemini-2.0-flash"
        mock_settings.return_value.google_api_key = "test-key"

        # Clear cache
        from src.agents import nodes
        nodes._llm_cache.clear()

        mock_llm = MagicMock()
        mock_chat_class.return_value = mock_llm

        result = get_llm(temperature=0.5)

        mock_chat_class.assert_called_once_with(
            model="gemini-2.0-flash",
            google_api_key="test-key",
            temperature=0.5,
        )
        assert result == mock_llm

    @patch("src.agents.nodes.get_settings")
    @patch("src.agents.nodes.ChatGoogleGenerativeAI")
    def test_get_llm_uses_cache(self, mock_chat_class, mock_settings):
        """Test get_llm returns cached instance."""
        mock_settings.return_value.gemini_model = "gemini-2.0-flash"
        mock_settings.return_value.google_api_key = "test-key"

        # Clear cache and add a mock
        from src.agents import nodes
        nodes._llm_cache.clear()

        mock_llm = MagicMock()
        mock_chat_class.return_value = mock_llm

        # First call creates instance
        result1 = get_llm(temperature=0.3)
        # Second call with same temp should use cache
        result2 = get_llm(temperature=0.3)

        # Should only create once
        assert mock_chat_class.call_count == 1
        assert result1 == result2

    @patch("src.agents.nodes.get_llm")
    def test_get_llm_with_tools(self, mock_get_llm):
        """Test get_llm_with_tools binds tools to LLM."""
        mock_llm = MagicMock()
        mock_bound_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_bound_llm
        mock_get_llm.return_value = mock_llm

        result = get_llm_with_tools()

        mock_llm.bind_tools.assert_called_once()
        assert result == mock_bound_llm


class TestHelperFunctions:
    """Test cases for helper functions."""

    def test_get_comparison_cities(self):
        """Test default comparison cities list."""
        cities = _get_comparison_cities()

        assert len(cities) == 10
        assert "London" in cities
        assert "Paris" in cities
        assert "Tokyo" in cities

    def test_india_major_cities_list(self):
        """Test India major cities constant."""
        assert len(INDIA_MAJOR_CITIES) >= 10
        assert "Delhi" in INDIA_MAJOR_CITIES
        assert "Mumbai" in INDIA_MAJOR_CITIES
        assert "Bangalore" in INDIA_MAJOR_CITIES

    def test_extract_city_from_query_weather_in_pattern(self):
        """Test city extraction with 'weather in' pattern."""
        city = _extract_city_from_query("What's the weather in London?")
        assert city == "London"

    def test_extract_city_from_query_at_pattern(self):
        """Test city extraction with 'at' pattern."""
        city = _extract_city_from_query("Weather at Paris")
        assert city == "Paris"

    def test_extract_city_from_query_for_pattern(self):
        """Test city extraction with 'for' pattern."""
        city = _extract_city_from_query("Get forecast for Tokyo")
        assert city == "Tokyo"

    def test_extract_city_from_query_city_weather_pattern(self):
        """Test city extraction with 'City weather' pattern."""
        city = _extract_city_from_query("Berlin weather today")
        assert city == "Berlin"

    def test_extract_city_from_query_known_city(self):
        """Test city extraction for known cities."""
        city = _extract_city_from_query("is it raining in tokyo")
        assert city is not None
        assert city.lower() == "tokyo"

    def test_extract_city_from_query_no_match(self):
        """Test city extraction with ambiguous query."""
        # Simple query without a city name
        city = _extract_city_from_query("Hello there friend")
        assert city is None


class TestWeatherNodeAdvanced:
    """Additional test cases for weather node."""

    @patch("src.agents.nodes.get_weather")
    def test_weather_node_with_precomputed_city(self, mock_weather):
        """Test weather node uses pre-computed city from query_analysis."""
        mock_weather.invoke.return_value = "Weather data for Paris"

        state: AgentState = {
            "messages": [],
            "query_type": "weather",
            "current_query": "What's the weather?",
            "tool_results": "",
            "final_response": "",
            "session_id": "test-session",
            "query_analysis": {
                "extracted_city": "Paris",
                "is_comparison": False,
                "comparison_type": None,
            },
        }

        result = weather_node(state)

        assert result["tool_results"] == "Weather data for Paris"
        call_args = mock_weather.invoke.call_args
        assert call_args[0][0]["city"] == "Paris"

    @patch("src.agents.nodes._fetch_weather_parallel")
    def test_weather_node_comparison_coldest(self, mock_fetch):
        """Test weather node handles coldest comparison query."""
        mock_fetch.return_value = [
            {"city": "Delhi", "temperature": 35.0, "full_data": "Delhi weather"},
            {"city": "Mumbai", "temperature": 30.0, "full_data": "Mumbai weather"},
            {"city": "Shimla", "temperature": 15.0, "full_data": "Shimla weather"},
        ]

        state: AgentState = {
            "messages": [],
            "query_type": "weather",
            "current_query": "What's the coldest city in India?",
            "tool_results": "",
            "final_response": "",
            "session_id": "test-session",
            "query_analysis": {
                "is_comparison": True,
                "comparison_type": "coldest",
                "extracted_city": None,
            },
        }

        result = weather_node(state)

        assert "Coldest" in result["tool_results"]
        assert "Shimla" in result["tool_results"]

    @patch("src.agents.nodes._fetch_weather_parallel")
    def test_weather_node_comparison_hottest(self, mock_fetch):
        """Test weather node handles hottest comparison query."""
        mock_fetch.return_value = [
            {"city": "Delhi", "temperature": 40.0, "full_data": "Delhi weather"},
            {"city": "Shimla", "temperature": 15.0, "full_data": "Shimla weather"},
        ]

        state: AgentState = {
            "messages": [],
            "query_type": "weather",
            "current_query": "What's the hottest city?",
            "tool_results": "",
            "final_response": "",
            "session_id": "test-session",
            "query_analysis": {
                "is_comparison": True,
                "comparison_type": "hottest",
                "extracted_city": None,
            },
        }

        result = weather_node(state)

        assert "Hottest" in result["tool_results"]
        assert "Delhi" in result["tool_results"]

    @patch("src.agents.nodes.get_weather")
    def test_weather_node_defaults_to_london(self, mock_weather):
        """Test weather node defaults to London when no city found."""
        mock_weather.invoke.return_value = "Weather data for London"

        state: AgentState = {
            "messages": [],
            "query_type": "weather",
            "current_query": "How's the weather?",
            "tool_results": "",
            "final_response": "",
            "session_id": "test-session",
            "query_analysis": {
                "extracted_city": "none",  # Explicit invalid value
                "is_comparison": False,
            },
        }

        result = weather_node(state)

        # Should default to London
        call_args = mock_weather.invoke.call_args
        assert call_args[0][0]["city"] == "London"
        assert result["tool_results"] == "Weather data for London"


class TestResponseNodeAdvanced:
    """Additional test cases for response node."""

    @patch("src.agents.nodes.get_llm")
    def test_response_node_general_with_context(self, mock_get_llm):
        """Test response generation for general queries with context."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "I can help with weather and documents!"
        mock_llm.invoke.return_value = mock_response
        mock_get_llm.return_value = mock_llm

        state: AgentState = {
            "messages": [],
            "query_type": "general",
            "current_query": "What can you do?",
            "tool_results": "",
            "final_response": "",
            "session_id": "test-session",
            "conversation_context": "Previous chat context",
            "memory_context": "User likes sunny weather",
        }

        result = response_node(state)

        assert result["final_response"] == "I can help with weather and documents!"
        # Verify context was included in prompt
        call_args = mock_llm.invoke.call_args[0][0]
        assert "Previous chat context" in call_args
        assert "User likes sunny weather" in call_args

    @patch("src.agents.nodes.get_llm")
    def test_response_node_weather_comparison(self, mock_get_llm):
        """Test response node handles weather comparison results."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "The coldest city is Shimla at 15°C!"
        mock_llm.invoke.return_value = mock_response
        mock_get_llm.return_value = mock_llm

        state: AgentState = {
            "messages": [],
            "query_type": "weather",
            "current_query": "What's the coldest city in India?",
            "tool_results": "**Coldest Cities**\n1. Shimla: 15°C\n2. Darjeeling: 18°C",
            "final_response": "",
            "session_id": "test-session",
        }

        result = response_node(state)

        assert "coldest" in result["final_response"].lower() or "Shimla" in result["final_response"]
