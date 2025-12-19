"""Cache and session service using Redis."""

import json
from typing import Any, Optional
import redis
from src.config import get_settings


class CacheService:
    """Service for caching and session management using Redis."""

    _instance: Optional["CacheService"] = None
    _client: Optional[redis.Redis] = None

    def __new__(cls) -> "CacheService":
        """Singleton pattern for cache service."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        """Initialize Redis client."""
        if self._client is None:
            settings = get_settings()
            self._client = redis.from_url(
                settings.redis_url,
                decode_responses=True,
            )
            self._default_ttl = settings.cache_ttl_seconds

    def get(self, key: str) -> Optional[Any]:
        """Get a value from cache.

        Args:
            key: Cache key

        Returns:
            Cached value or None if not found
        """
        value = self._client.get(key)
        if value:
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value
        return None

    def set(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None,
    ) -> bool:
        """Set a value in cache.

        Args:
            key: Cache key
            value: Value to cache
            ttl: Time-to-live in seconds (uses default if not specified)

        Returns:
            True if successful
        """
        ttl = ttl or self._default_ttl
        serialized = json.dumps(value) if not isinstance(value, str) else value
        return self._client.setex(key, ttl, serialized)

    def delete(self, key: str) -> bool:
        """Delete a key from cache.

        Args:
            key: Cache key

        Returns:
            True if key was deleted
        """
        return bool(self._client.delete(key))

    def exists(self, key: str) -> bool:
        """Check if a key exists in cache.

        Args:
            key: Cache key

        Returns:
            True if key exists
        """
        return bool(self._client.exists(key))

    # Session management methods
    def create_session(self, session_id: str, data: dict) -> bool:
        """Create a new session.

        Args:
            session_id: Unique session identifier
            data: Session data

        Returns:
            True if successful
        """
        key = f"session:{session_id}"
        return self.set(key, data, ttl=86400)  # 24 hour TTL

    def get_session(self, session_id: str) -> Optional[dict]:
        """Get session data.

        Args:
            session_id: Session identifier

        Returns:
            Session data or None
        """
        key = f"session:{session_id}"
        return self.get(key)

    def update_session(self, session_id: str, data: dict) -> bool:
        """Update session data.

        Args:
            session_id: Session identifier
            data: Updated session data

        Returns:
            True if successful
        """
        key = f"session:{session_id}"
        existing = self.get(key)
        if existing:
            existing.update(data)
            return self.set(key, existing, ttl=86400)
        return self.create_session(session_id, data)

    def delete_session(self, session_id: str) -> bool:
        """Delete a session.

        Args:
            session_id: Session identifier

        Returns:
            True if deleted
        """
        key = f"session:{session_id}"
        return self.delete(key)

    def add_to_conversation(
        self,
        session_id: str,
        role: str,
        content: str,
    ) -> bool:
        """Add a message to conversation history.

        Args:
            session_id: Session identifier
            role: Message role (user/assistant)
            content: Message content

        Returns:
            True if successful
        """
        key = f"conversation:{session_id}"
        message = json.dumps({"role": role, "content": content})
        self._client.rpush(key, message)
        self._client.expire(key, 86400)  # 24 hour TTL
        return True

    def get_conversation(self, session_id: str, limit: int = 50) -> list[dict]:
        """Get conversation history.

        Args:
            session_id: Session identifier
            limit: Maximum messages to retrieve

        Returns:
            List of conversation messages
        """
        key = f"conversation:{session_id}"
        messages = self._client.lrange(key, -limit, -1)
        return [json.loads(m) for m in messages]

    def clear_conversation(self, session_id: str) -> bool:
        """Clear conversation history.

        Args:
            session_id: Session identifier

        Returns:
            True if cleared
        """
        key = f"conversation:{session_id}"
        return self.delete(key)

    # Document processing cache
    def cache_document_status(
        self,
        document_id: str,
        status: str,
        metadata: Optional[dict] = None,
    ) -> bool:
        """Cache document processing status.

        Args:
            document_id: Document identifier
            status: Processing status
            metadata: Optional metadata

        Returns:
            True if successful
        """
        key = f"doc_status:{document_id}"
        data = {"status": status, **(metadata or {})}
        return self.set(key, data, ttl=3600)  # 1 hour TTL

    def get_document_status(self, document_id: str) -> Optional[dict]:
        """Get document processing status.

        Args:
            document_id: Document identifier

        Returns:
            Status dict or None
        """
        key = f"doc_status:{document_id}"
        return self.get(key)

    def health_check(self) -> bool:
        """Check Redis connectivity.

        Returns:
            True if Redis is healthy
        """
        try:
            return self._client.ping()
        except Exception:
            return False

    # Weather cache methods
    def cache_weather(
        self,
        city: str,
        country_code: Optional[str],
        weather_data: str,
        ttl: int = 300,  # 5 minutes default
    ) -> bool:
        """Cache weather data for a city.

        Args:
            city: City name
            country_code: Optional country code
            weather_data: Weather response string
            ttl: Cache TTL in seconds (default 5 minutes)

        Returns:
            True if successful
        """
        key = f"weather:{city.lower()}:{country_code or 'any'}"
        return self.set(key, weather_data, ttl=ttl)

    def get_cached_weather(
        self,
        city: str,
        country_code: Optional[str] = None,
    ) -> Optional[str]:
        """Get cached weather data for a city.

        Args:
            city: City name
            country_code: Optional country code

        Returns:
            Cached weather string or None
        """
        key = f"weather:{city.lower()}:{country_code or 'any'}"
        return self.get(key)


def cached_weather(ttl: int = 300, maxsize: int = 128):
    """Decorator for caching weather API responses.

    Multi-layer caching strategy :
    1. LRU cache: In-process memory for fastest access (hot data)
    2. Redis cache: Distributed cache for persistence across requests
    3. Fallback memory cache: When Redis is unavailable

    Args:
        ttl: Cache TTL in seconds (default 5 minutes)
        maxsize: Max size for LRU cache (default 128 entries)

    Usage:
        @cached_weather(ttl=300)
        def get_weather(city: str, country_code: str = None, units: str = "metric") -> str:
            ...
    """
    from functools import wraps, lru_cache
    from typing import Callable
    import time

    # Fallback memory cache with TTL support
    _memory_cache: dict[str, tuple[str, float]] = {}

    def decorator(func: Callable) -> Callable:
        # L1 Cache: LRU for hot data (in-process, fastest)
        @lru_cache(maxsize=maxsize)
        def _lru_cached_call(city_lower: str, country_code: Optional[str], units: str, cache_buster: int) -> str:
            """LRU cached call with time-based cache busting.

            Args:
                cache_buster: Time-based key component for TTL invalidation.
                              Changes value every TTL seconds, causing cache miss.
            """
            _ = cache_buster  # Used as cache key for TTL-based invalidation
            return func(city_lower.title(), country_code, units)

        @wraps(func)
        def wrapper(city: str, country_code: Optional[str] = None, units: str = "metric") -> str:
            city_lower = city.lower()
            cache_key = f"{city_lower}:{country_code or 'any'}:{units}"

            # Calculate cache buster (changes every TTL seconds for LRU invalidation)
            cache_buster = int(time.time() // ttl)

            # L1: Try LRU cache first (fastest, in-process)
            try:
                return _lru_cached_call(city_lower, country_code, units, cache_buster)
            except Exception:
                pass  # LRU miss or error, try next layer

            # L2: Try Redis cache (distributed, persistent)
            try:
                cache = CacheService()
                cached = cache.get_cached_weather(city, country_code)
                if cached:
                    return cached
            except Exception:
                # Redis unavailable, try fallback memory cache
                if cache_key in _memory_cache:
                    value, timestamp = _memory_cache[cache_key]
                    if time.time() - timestamp < ttl:
                        return value

            # Cache miss across all layers - call actual function
            result = func(city, country_code, units)

            # Store in L2 (Redis) cache
            try:
                cache = CacheService()
                cache.cache_weather(city, country_code, result, ttl)
            except Exception:
                # Redis unavailable, use fallback memory cache
                _memory_cache[cache_key] = (result, time.time())
                # Limit fallback cache size (FIFO eviction)
                if len(_memory_cache) > maxsize:
                    oldest = min(_memory_cache.keys(), key=lambda k: _memory_cache[k][1])
                    del _memory_cache[oldest]

            return result

        # Expose cache control methods
        wrapper.cache_clear = _lru_cached_call.cache_clear
        wrapper.cache_info = _lru_cached_call.cache_info

        return wrapper
    return decorator
