"""Pytest configuration and fixtures for WeatherApp AI tests."""

import os
import pytest
from unittest.mock import MagicMock, patch


@pytest.fixture(autouse=True)
def mock_env_vars(monkeypatch):
    """Set up mock environment variables for testing."""
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-api-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://test.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-mini")
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")
    monkeypatch.setenv("OPENWEATHERMAP_API_KEY", "test-weather-key")
    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.setenv("MINIO_ENDPOINT", "localhost:9000")
    monkeypatch.setenv("MINIO_ACCESS_KEY", "minioadmin")
    monkeypatch.setenv("MINIO_SECRET_KEY", "minioadmin")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("LANGCHAIN_API_KEY", "test-langsmith-key")


@pytest.fixture
def mock_llm_response():
    """Create a mock LLM response."""
    mock_response = MagicMock()
    mock_response.content = "Test response from LLM"
    return mock_response


@pytest.fixture
def mock_weather_data():
    """Create mock weather API response data."""
    return {
        "name": "London",
        "sys": {"country": "GB"},
        "main": {
            "temp": 15.5,
            "feels_like": 14.2,
            "temp_min": 13.0,
            "temp_max": 17.0,
            "humidity": 72,
            "pressure": 1015,
        },
        "weather": [{"description": "partly cloudy"}],
        "wind": {"speed": 5.2},
        "visibility": 10000,
    }


@pytest.fixture
def mock_qdrant_client():
    """Create a mock Qdrant client."""
    mock_client = MagicMock()
    mock_client.get_collections.return_value.collections = []
    mock_client.search.return_value = []
    mock_client.scroll.return_value = ([], None)
    return mock_client


@pytest.fixture
def mock_redis_client():
    """Create a mock Redis client."""
    mock_client = MagicMock()
    mock_client.get.return_value = None
    mock_client.setex.return_value = True
    mock_client.ping.return_value = True
    return mock_client


@pytest.fixture
def mock_minio_client():
    """Create a mock MinIO client."""
    mock_client = MagicMock()
    mock_client.bucket_exists.return_value = True
    mock_client.list_objects.return_value = []
    return mock_client


@pytest.fixture
def sample_pdf_content():
    """Create sample PDF content for testing."""
    # This is a minimal valid PDF
    return b"""%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj
2 0 obj
<< /Type /Pages /Kids [3 0 R] /Count 1 >>
endobj
3 0 obj
<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>
endobj
4 0 obj
<< /Length 44 >>
stream
BT
/F1 12 Tf
100 700 Td
(Test Document) Tj
ET
endstream
endobj
xref
0 5
0000000000 65535 f
0000000009 00000 n
0000000058 00000 n
0000000115 00000 n
0000000206 00000 n
trailer
<< /Size 5 /Root 1 0 R >>
startxref
300
%%EOF"""


@pytest.fixture
def sample_agent_state():
    """Create a sample agent state for testing."""
    return {
        "messages": [],
        "query_type": "unknown",
        "current_query": "What's the weather in London?",
        "tool_results": "",
        "final_response": "",
        "session_id": "test-session-123",
    }
