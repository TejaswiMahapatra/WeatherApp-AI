"""Unit tests for the weather tool.

Tests API handling and response formatting.
"""

import pytest
from unittest.mock import patch, MagicMock
import httpx
from src.tools.weather_tool import get_weather, _format_weather_response, _build_location_query


class TestWeatherTool:
    """Test cases for weather tool functionality."""

    def test_build_location_query_city_only(self):
        """Test location query with city only."""
        result = _build_location_query("London")
        assert result == "London"

    def test_build_location_query_with_country(self):
        """Test location query with city and country code."""
        result = _build_location_query("London", "GB")
        assert result == "London,GB"

    def test_format_weather_response_metric(self, mock_weather_data):
        """Test weather response formatting with metric units."""
        result = _format_weather_response(mock_weather_data, "metric")

        assert "London, GB" in result
        assert "15.5°C" in result
        assert "partly cloudy" in result.lower()
        assert "72%" in result
        assert "5.2 m/s" in result

    def test_format_weather_response_imperial(self, mock_weather_data):
        """Test weather response formatting with imperial units."""
        result = _format_weather_response(mock_weather_data, "imperial")

        assert "°F" in result
        assert "mph" in result

    @patch("src.tools.weather_tool.get_settings")
    @patch("httpx.Client")
    def test_get_weather_success(self, mock_client_class, mock_settings, mock_weather_data):
        """Test successful weather API call."""
        # Setup mocks
        mock_settings.return_value.openweathermap_api_key = "test-key"

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = mock_weather_data

        mock_client = MagicMock()
        mock_client.__enter__.return_value.get.return_value = mock_response
        mock_client_class.return_value = mock_client

        # Execute
        result = get_weather.invoke({"city": "London", "units": "metric"})

        # Verify
        assert "London" in result
        assert "Temperature" in result

    @patch("src.tools.weather_tool.get_settings")
    @patch("httpx.Client")
    def test_get_weather_city_not_found(self, mock_client_class, mock_settings):
        """Test weather API with invalid city."""
        mock_settings.return_value.openweathermap_api_key = "test-key"

        mock_response = MagicMock()
        mock_response.status_code = 404

        mock_client = MagicMock()
        mock_client.__enter__.return_value.get.return_value = mock_response
        mock_client_class.return_value = mock_client

        result = get_weather.invoke({"city": "InvalidCityXYZ"})

        assert "Could not find weather data" in result

    @patch("src.tools.weather_tool.get_settings")
    @patch("src.tools.weather_tool.httpx.Client")
    def test_get_weather_api_auth_error(self, mock_client_class, mock_settings):
        """Test weather API with authentication error."""
        mock_settings.return_value.openweathermap_api_key = "invalid-key"

        mock_response = MagicMock()
        mock_response.status_code = 401

        mock_client = MagicMock()
        mock_client.__enter__.return_value.get.return_value = mock_response
        mock_client_class.return_value = mock_client

        # Use unique city to bypass cache
        result = get_weather.invoke({"city": "AuthTestCity401"})

        assert "authentication failed" in result.lower()

    @patch("src.tools.weather_tool.get_settings")
    @patch("src.tools.weather_tool.httpx.Client")
    def test_get_weather_timeout(self, mock_client_class, mock_settings):
        """Test weather API timeout handling."""
        mock_settings.return_value.openweathermap_api_key = "test-key"

        mock_client = MagicMock()
        mock_client.__enter__.return_value.get.side_effect = httpx.TimeoutException("Timeout")
        mock_client_class.return_value = mock_client

        # Use unique city to bypass cache
        result = get_weather.invoke({"city": "TimeoutTestCity"})

        assert "timed out" in result.lower()

    def test_get_weather_with_country_code(self):
        """Test weather tool accepts country code parameter."""
        # This tests the tool schema accepts the parameter
        schema = get_weather.args_schema.model_json_schema()

        assert "city" in schema["properties"]
        assert "country_code" in schema["properties"]
        assert "units" in schema["properties"]

    def test_weather_tool_description(self):
        """Test weather tool has proper description for LLM."""
        assert "weather" in get_weather.description.lower()
        assert "temperature" in get_weather.description.lower()
