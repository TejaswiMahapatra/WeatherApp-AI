"""Weather tool using OpenWeatherMap API.

Includes multi-layer caching (LRU + Redis) for optimized performance.
"""

from typing import Any, Optional
import httpx
from langchain_core.tools import tool
from src.config import get_settings
from src.services.cache_service import cached_weather


def _build_location_query(city: str, country_code: Optional[str] = None) -> str:
    """Build location query string for API."""
    if country_code:
        return f"{city},{country_code}"
    return city


def _format_weather_response(data: dict[str, Any], units: str) -> str:
    """Format weather API response into readable string."""
    temp_unit = "°C" if units == "metric" else "°F" if units == "imperial" else "K"
    speed_unit = "m/s" if units == "metric" else "mph" if units == "imperial" else "m/s"

    weather_desc = data["weather"][0]["description"].capitalize()
    main = data["main"]
    wind = data["wind"]
    location = f"{data['name']}, {data['sys']['country']}"

    return f"""**Current Weather in {location}**

    Temperature: {main['temp']}{temp_unit} (Feels like: {main['feels_like']}{temp_unit})
    Min/Max: {main['temp_min']}{temp_unit} / {main['temp_max']}{temp_unit}
    Conditions: {weather_desc}
    Humidity: {main['humidity']}%
    Wind Speed: {wind['speed']} {speed_unit}
    Pressure: {main['pressure']} hPa
    Visibility: {data.get('visibility', 'N/A')} meters
"""


def _fetch_weather_from_api(
    city: str,
    country_code: Optional[str] = None,
    units: str = "metric",
) -> str:
    """Internal function to fetch weather from OpenWeatherMap API.

    This is the actual API call, wrapped by caching layer.
    """
    settings = get_settings()
    location = _build_location_query(city, country_code)

    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {
        "q": location,
        "appid": settings.openweathermap_api_key,
        "units": units,
    }

    try:
        with httpx.Client(timeout=10.0) as client:
            response = client.get(url, params=params)

            if response.status_code == 404:
                return f"Could not find weather data for '{city}'. Please check the city name and try again."

            if response.status_code == 401:
                return "Weather API authentication failed. Please check the API key."

            response.raise_for_status()
            data = response.json()

            return _format_weather_response(data, units)

    except httpx.TimeoutException:
        return "Weather API request timed out. Please try again."
    except httpx.HTTPError as e:
        return f"Error fetching weather data: {str(e)}"
    except Exception as e:
        return f"Unexpected error getting weather: {str(e)}"


# Apply multi-layer caching (LRU + Redis) with 5-minute TTL
@cached_weather(ttl=300, maxsize=128)
def _cached_fetch_weather(
    city: str,
    country_code: Optional[str] = None,
    units: str = "metric",
) -> str:
    """Cached weather fetch with multi-layer caching."""
    return _fetch_weather_from_api(city, country_code, units)


@tool
def get_weather(
    city: str,
    country_code: Optional[str] = None,
    units: str = "metric",
) -> str:
    """Get current weather information for a specific city.

    Use this tool when the user asks about weather conditions, temperature,
    humidity, wind speed, or any weather-related questions for a location.

    Uses multi-layer caching (LRU + Redis) for optimized performance:
    - Repeated queries for same city return cached results
    - Cache TTL: 5 minutes (weather data freshness)

    Args:
        city: The city name to get weather for (e.g., 'London', 'New York')
        country_code: Optional ISO 3166 country code (e.g., 'US', 'GB')
        units: Temperature units - 'metric' (Celsius), 'imperial' (Fahrenheit), or 'standard' (Kelvin)

    Returns:
        Formatted weather information string
    """
    return _cached_fetch_weather(city, country_code, units)


# Export for convenience
WeatherTool = get_weather


def get_weather_tool():
    """Factory function to get weather tool."""
    return get_weather
