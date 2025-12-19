"""Unit tests for cache service.

Tests Redis caching functionality.
"""

from unittest.mock import patch, MagicMock
import json


class TestCacheService:
    """Test cases for CacheService."""

    @patch("src.services.cache_service.redis")
    @patch("src.services.cache_service.get_settings")
    def test_initialization(self, mock_settings, mock_redis):
        """Test cache service initialization."""
        mock_settings.return_value.redis_url = "redis://localhost:6379"
        mock_settings.return_value.cache_ttl_seconds = 300

        from src.services.cache_service import CacheService
        CacheService._instance = None
        CacheService._client = None

        mock_client = MagicMock()
        mock_redis.from_url.return_value = mock_client

        service = CacheService()

        mock_redis.from_url.assert_called_once_with(
            "redis://localhost:6379",
            decode_responses=True,
        )

    @patch("src.services.cache_service.redis")
    @patch("src.services.cache_service.get_settings")
    def test_singleton_pattern(self, mock_settings, mock_redis):
        """Test singleton pattern."""
        mock_settings.return_value.redis_url = "redis://localhost:6379"
        mock_settings.return_value.cache_ttl_seconds = 300

        from src.services.cache_service import CacheService
        CacheService._instance = None
        CacheService._client = None

        service1 = CacheService()
        service2 = CacheService()

        assert service1 is service2

    @patch("src.services.cache_service.redis")
    @patch("src.services.cache_service.get_settings")
    def test_get_returns_parsed_json(self, mock_settings, mock_redis):
        """Test get returns parsed JSON value."""
        mock_settings.return_value.redis_url = "redis://localhost:6379"
        mock_settings.return_value.cache_ttl_seconds = 300

        from src.services.cache_service import CacheService
        CacheService._instance = None
        CacheService._client = None

        mock_client = MagicMock()
        mock_client.get.return_value = '{"key": "value"}'
        mock_redis.from_url.return_value = mock_client

        service = CacheService()
        result = service.get("test_key")

        assert result == {"key": "value"}
        mock_client.get.assert_called_once_with("test_key")

    @patch("src.services.cache_service.redis")
    @patch("src.services.cache_service.get_settings")
    def test_get_returns_string_on_json_error(self, mock_settings, mock_redis):
        """Test get returns raw string when JSON parsing fails."""
        mock_settings.return_value.redis_url = "redis://localhost:6379"
        mock_settings.return_value.cache_ttl_seconds = 300

        from src.services.cache_service import CacheService
        CacheService._instance = None
        CacheService._client = None

        mock_client = MagicMock()
        mock_client.get.return_value = "not valid json"
        mock_redis.from_url.return_value = mock_client

        service = CacheService()
        result = service.get("test_key")

        assert result == "not valid json"

    @patch("src.services.cache_service.redis")
    @patch("src.services.cache_service.get_settings")
    def test_get_returns_none_for_missing_key(self, mock_settings, mock_redis):
        """Test get returns None for missing key."""
        mock_settings.return_value.redis_url = "redis://localhost:6379"
        mock_settings.return_value.cache_ttl_seconds = 300

        from src.services.cache_service import CacheService
        CacheService._instance = None
        CacheService._client = None

        mock_client = MagicMock()
        mock_client.get.return_value = None
        mock_redis.from_url.return_value = mock_client

        service = CacheService()
        result = service.get("missing_key")

        assert result is None

    @patch("src.services.cache_service.redis")
    @patch("src.services.cache_service.get_settings")
    def test_set_with_dict_value(self, mock_settings, mock_redis):
        """Test set serializes dict values."""
        mock_settings.return_value.redis_url = "redis://localhost:6379"
        mock_settings.return_value.cache_ttl_seconds = 300

        from src.services.cache_service import CacheService
        CacheService._instance = None
        CacheService._client = None

        mock_client = MagicMock()
        mock_client.setex.return_value = True
        mock_redis.from_url.return_value = mock_client

        service = CacheService()
        result = service.set("test_key", {"data": "value"})

        assert result is True
        mock_client.setex.assert_called_once()
        call_args = mock_client.setex.call_args[0]
        assert call_args[0] == "test_key"
        assert call_args[1] == 300
        assert json.loads(call_args[2]) == {"data": "value"}

    @patch("src.services.cache_service.redis")
    @patch("src.services.cache_service.get_settings")
    def test_set_with_custom_ttl(self, mock_settings, mock_redis):
        """Test set with custom TTL."""
        mock_settings.return_value.redis_url = "redis://localhost:6379"
        mock_settings.return_value.cache_ttl_seconds = 300

        from src.services.cache_service import CacheService
        CacheService._instance = None
        CacheService._client = None

        mock_client = MagicMock()
        mock_client.setex.return_value = True
        mock_redis.from_url.return_value = mock_client

        service = CacheService()
        service.set("test_key", "value", ttl=600)

        call_args = mock_client.setex.call_args[0]
        assert call_args[1] == 600

    @patch("src.services.cache_service.redis")
    @patch("src.services.cache_service.get_settings")
    def test_delete(self, mock_settings, mock_redis):
        """Test delete removes key."""
        mock_settings.return_value.redis_url = "redis://localhost:6379"
        mock_settings.return_value.cache_ttl_seconds = 300

        from src.services.cache_service import CacheService
        CacheService._instance = None
        CacheService._client = None

        mock_client = MagicMock()
        mock_client.delete.return_value = 1
        mock_redis.from_url.return_value = mock_client

        service = CacheService()
        result = service.delete("test_key")

        assert result is True
        mock_client.delete.assert_called_once_with("test_key")

    @patch("src.services.cache_service.redis")
    @patch("src.services.cache_service.get_settings")
    def test_exists(self, mock_settings, mock_redis):
        """Test exists checks key presence."""
        mock_settings.return_value.redis_url = "redis://localhost:6379"
        mock_settings.return_value.cache_ttl_seconds = 300

        from src.services.cache_service import CacheService
        CacheService._instance = None
        CacheService._client = None

        mock_client = MagicMock()
        mock_client.exists.return_value = 1
        mock_redis.from_url.return_value = mock_client

        service = CacheService()
        result = service.exists("test_key")

        assert result is True
        mock_client.exists.assert_called_once_with("test_key")

    @patch("src.services.cache_service.redis")
    @patch("src.services.cache_service.get_settings")
    def test_create_session(self, mock_settings, mock_redis):
        """Test create_session stores session data."""
        mock_settings.return_value.redis_url = "redis://localhost:6379"
        mock_settings.return_value.cache_ttl_seconds = 300
        mock_settings.return_value.session_ttl_seconds = 3600

        from src.services.cache_service import CacheService
        CacheService._instance = None
        CacheService._client = None

        mock_client = MagicMock()
        mock_client.setex.return_value = True
        mock_redis.from_url.return_value = mock_client

        service = CacheService()
        result = service.create_session("session-123", {"user": "test"})

        assert result is True
