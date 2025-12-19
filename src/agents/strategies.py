"""Query processing strategies using Strategy Pattern.

This module implements design patterns for optimizing query processing:
- Protocol-based interfaces for dependency injection
- Strategy Pattern for different processing complexities
- Factory Pattern for strategy selection
- Clean separation of concerns

The goal is to reduce latency by intelligently choosing between:
- Fast path: Pattern matching + single LLM call for simple queries
- Full path: Multi-step LLM reasoning for complex queries
"""

import re
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional, Protocol, runtime_checkable
from langchain_google_genai import ChatGoogleGenerativeAI
from src.config import get_settings


class QueryComplexity(Enum):
    """Query complexity levels for routing."""
    SIMPLE = auto()      # Single city, direct question
    MODERATE = auto()    # Follow-up with clear context
    COMPLEX = auto()     # Comparison, multi-city, ambiguous


class QueryType(Enum):
    """Query classification types."""
    WEATHER = "weather"
    DOCUMENT = "document"
    GENERAL = "general"


@dataclass(frozen=True)
class QueryAnalysis:
    """Immutable result of query analysis."""
    query_type: QueryType
    complexity: QueryComplexity
    extracted_city: Optional[str] = None
    is_comparison: bool = False
    comparison_type: Optional[str] = None  # coldest, hottest, etc.
    confidence: float = 1.0


@runtime_checkable
class QueryClassifier(Protocol):
    """Protocol for query classification strategies."""

    def classify(self, query: str, context: str = "") -> QueryAnalysis:
        """Classify a query and extract relevant information."""
        ...


@runtime_checkable
class WeatherQueryProcessor(Protocol):
    """Protocol for weather query processing strategies."""

    def process(self, query: str, analysis: QueryAnalysis, context: str = "") -> dict:
        """Process a weather query and return structured data."""
        ...


class PatternBasedClassifier:
    """Fast classifier using regex patterns and heuristics.

    This is the "fast path" classifier that avoids LLM calls for
    clearly identifiable query patterns.
    """

    # Compiled patterns for efficiency
    WEATHER_PATTERNS = [
        re.compile(r'\b(weather|temperature|temp|forecast|rain|snow|humid|wind|sunny|cloudy|cold|hot|warm)\b', re.I),
        re.compile(r'\b(degrees?|celsius|fahrenheit|°[cf])\b', re.I),
    ]

    COMPARISON_PATTERNS = [
        re.compile(r'\b(coldest|hottest|warmest|coolest|most humid|driest)\b', re.I),
        re.compile(r'\b(compare|comparison|versus|vs\.?|which.*(?:cold|hot|warm))\b', re.I),
    ]

    DOCUMENT_PATTERNS = [
        # Core document-related terms (but NOT just "guide" alone - too generic)
        re.compile(r'\b(document|pdf|file|upload(ed)?|contract|agreement|clause|section)\b', re.I),
        # Search within documents
        re.compile(r'\b(search|find|look\s*up).*\b(in|from)\b.*\b(document|pdf|file)\b', re.I),
        # Summarize/explain + document context
        re.compile(r'\b(summarize|summarise|explain|describe|tell me about)\b.*\b(document|pdf|file|upload(ed)?|guide)\b', re.I),
        # Questions about documents/availability
        re.compile(r'\b(what|which).*\b(document|pdf|file)s?\b.*\b(available|uploaded|have)\b', re.I),
        # "weather guide" or similar guide references (RAG content)
        re.compile(r'\bweather[\s_-]?guide\b', re.I),
    ]

    GENERAL_PATTERNS = [
        re.compile(r'^(hi|hello|hey|greetings|good\s*(morning|afternoon|evening))\b', re.I),
        re.compile(r'\b(what can you do|help|capabilities|features)\b', re.I),
        re.compile(r'^(thanks?|thank you|bye|goodbye)\b', re.I),
    ]

    # City extraction patterns - order matters, more specific first
    CITY_AFTER_PREP_PATTERN = re.compile(
        r'\b(?:in|at|for|of)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s*[\?\.\,]?\s*$'
        r'|'
        r'\b(?:in|at|for|of)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b(?!\s+(?:the|a|is|are|was|were))',
        re.I
    )
    CITY_BEFORE_WEATHER_PATTERN = re.compile(
        r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+(?:weather|temperature|forecast)\b',
        re.I
    )

    KNOWN_CITIES = {
        'delhi', 'mumbai', 'bangalore', 'chennai', 'kolkata', 'hyderabad',
        'jaipur', 'pune', 'ahmedabad', 'surat', 'lucknow', 'kanpur',
        'london', 'paris', 'tokyo', 'new york', 'los angeles', 'chicago',
        'sydney', 'melbourne', 'toronto', 'vancouver', 'berlin', 'madrid',
        'rome', 'amsterdam', 'dubai', 'singapore', 'hong kong', 'seoul',
        'beijing', 'shanghai', 'bangkok', 'moscow', 'istanbul', 'cairo',
        'leh', 'srinagar', 'shimla', 'manali', 'gangtok', 'darjeeling',
        'dehradun', 'nainital', 'ooty', 'guwahati', 'bhubaneswar',
    }

    def classify(self, query: str, context: str = "") -> QueryAnalysis:
        """Classify query using pattern matching.

        Args:
            query: The user query to classify
            context: Conversation context (used to lower confidence for follow-ups)

        Returns QueryAnalysis with confidence < 1.0 if patterns are ambiguous,
        signaling that LLM-based classification should be used.
        """
        # Context affects confidence - if we have context, follow-ups are more likely
        has_context = bool(context.strip()) if context else False
        query_lower = query.lower()

        # Check for greetings/general first (highest confidence)
        for pattern in self.GENERAL_PATTERNS:
            if pattern.search(query):
                return QueryAnalysis(
                    query_type=QueryType.GENERAL,
                    complexity=QueryComplexity.SIMPLE,
                    confidence=0.95
                )

        # Check for document queries
        for pattern in self.DOCUMENT_PATTERNS:
            if pattern.search(query):
                return QueryAnalysis(
                    query_type=QueryType.DOCUMENT,
                    complexity=QueryComplexity.SIMPLE,
                    confidence=0.90
                )

        # Check for weather patterns
        is_weather = any(p.search(query) for p in self.WEATHER_PATTERNS)
        is_comparison = any(p.search(query) for p in self.COMPARISON_PATTERNS)

        if is_comparison:
            comparison_type = self._extract_comparison_type(query_lower)
            return QueryAnalysis(
                query_type=QueryType.WEATHER,
                complexity=QueryComplexity.COMPLEX,
                is_comparison=True,
                comparison_type=comparison_type,
                confidence=0.85
            )

        if is_weather:
            city = self._extract_city(query)
            complexity = QueryComplexity.SIMPLE if city else QueryComplexity.MODERATE
            # Lower confidence if no city found but we have context (likely follow-up)
            if city:
                confidence = 0.90
            elif has_context:
                confidence = 0.65  # Likely follow-up, needs LLM for context resolution
            else:
                confidence = 0.70

            return QueryAnalysis(
                query_type=QueryType.WEATHER,
                complexity=complexity,
                extracted_city=city,
                confidence=confidence
            )

        # Low confidence - needs LLM classification
        # Even lower if we have context (might be a follow-up to previous topic)
        base_confidence = 0.45 if has_context else 0.50
        return QueryAnalysis(
            query_type=QueryType.GENERAL,
            complexity=QueryComplexity.MODERATE,
            confidence=base_confidence
        )

    def _extract_city(self, query: str) -> Optional[str]:
        """Extract city name from query using patterns and known cities."""
        # First check against known cities (most reliable)
        query_lower = query.lower()
        for city in self.KNOWN_CITIES:
            if city in query_lower:
                return city.title()

        # Try "in/at/for/of <City>" pattern (e.g., "weather in Delhi")
        match = self.CITY_AFTER_PREP_PATTERN.search(query)
        if match:
            city = match.group(1) or match.group(2)
            if city and city.lower() not in {'the', 'a', 'is', 'are', 'what', 'how'}:
                return city.strip()

        # Try "<City> weather/temperature" pattern
        match = self.CITY_BEFORE_WEATHER_PATTERN.search(query)
        if match:
            city = match.group(1)
            if city and city.lower() not in {'the', 'a', 'is', 'are', 'what', 'how'}:
                return city.strip()

        return None

    def _extract_comparison_type(self, query: str) -> Optional[str]:
        """Extract comparison type from query."""
        if 'coldest' in query or 'coolest' in query:
            return 'coldest'
        if 'hottest' in query or 'warmest' in query:
            return 'hottest'
        if 'humid' in query:
            return 'most_humid'
        if 'driest' in query:
            return 'driest'
        return None


class LLMBasedClassifier:
    """LLM-based classifier for complex/ambiguous queries.

    This is the "full path" classifier that uses LLM reasoning
    for queries that pattern matching cannot confidently handle.
    """

    def __init__(self, llm: Optional[ChatGoogleGenerativeAI] = None):
        self._llm = llm

    @property
    def llm(self) -> ChatGoogleGenerativeAI:
        if self._llm is None:
            settings = get_settings()
            self._llm = ChatGoogleGenerativeAI(
                model=settings.gemini_model,
                google_api_key=settings.google_api_key,
                temperature=0.1,  # Low temp for classification
            )
        return self._llm

    def classify(self, query: str, context: str = "") -> QueryAnalysis:
        """Classify query using LLM reasoning."""
        context_section = f"\nConversation context:\n{context}" if context else ""

        prompt = f"""Analyze this query and respond with ONLY a JSON object (no markdown, no explanation):

Query: "{query}"{context_section}

JSON format:
{{"type": "weather"|"document"|"general", "city": "CityName"|null, "is_comparison": true|false, "comparison_type": "coldest"|"hottest"|null}}"""

        response = self.llm.invoke(prompt)

        # Parse response
        import json
        try:
            content = response.content.strip()
            # Clean potential markdown
            if content.startswith('```'):
                content = content.split('```')[1]
                if content.startswith('json'):
                    content = content[4:]

            data = json.loads(content)

            query_type = QueryType(data.get('type', 'general'))
            is_comparison = data.get('is_comparison', False)

            complexity = QueryComplexity.COMPLEX if is_comparison else QueryComplexity.SIMPLE

            return QueryAnalysis(
                query_type=query_type,
                complexity=complexity,
                extracted_city=data.get('city'),
                is_comparison=is_comparison,
                comparison_type=data.get('comparison_type'),
                confidence=0.95
            )
        except (json.JSONDecodeError, ValueError):
            # Fallback to general
            return QueryAnalysis(
                query_type=QueryType.GENERAL,
                complexity=QueryComplexity.SIMPLE,
                confidence=0.60
            )


class HybridClassifier:
    """Hybrid classifier that combines pattern and LLM-based approaches.

    Strategy:
    1. Try fast pattern-based classification first
    2. If confidence is high enough (>= threshold), use that result
    3. Otherwise, fall back to LLM-based classification

    This gives us the best of both worlds:
    - Fast response for clear queries (~0ms vs ~500ms)
    - Accurate handling of complex/ambiguous queries
    """

    def __init__(
        self,
        pattern_classifier: Optional[PatternBasedClassifier] = None,
        llm_classifier: Optional[LLMBasedClassifier] = None,
        confidence_threshold: float = 0.75,
    ):
        self._pattern_classifier = pattern_classifier or PatternBasedClassifier()
        self._llm_classifier = llm_classifier or LLMBasedClassifier()
        self._confidence_threshold = confidence_threshold

    def classify(self, query: str, context: str = "") -> QueryAnalysis:
        """Classify using hybrid approach."""
        # Fast path first
        pattern_result = self._pattern_classifier.classify(query, context)

        if pattern_result.confidence >= self._confidence_threshold:
            return pattern_result

        # Fall back to LLM for low-confidence cases
        return self._llm_classifier.classify(query, context)


class ClassifierFactory:
    """Factory for creating appropriate classifiers based on configuration."""

    _instance: Optional['ClassifierFactory'] = None

    def __new__(cls) -> 'ClassifierFactory':
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self._pattern_classifier = PatternBasedClassifier()
        self._llm_classifier: Optional[LLMBasedClassifier] = None
        self._hybrid_classifier: Optional[HybridClassifier] = None
        self._initialized = True

    def get_classifier(self, mode: str = "hybrid") -> QueryClassifier:
        """Get classifier instance based on mode.

        Args:
            mode: "fast" (pattern only), "accurate" (LLM only), or "hybrid" (default)
        """
        if mode == "fast":
            return self._pattern_classifier

        if mode == "accurate":
            if self._llm_classifier is None:
                self._llm_classifier = LLMBasedClassifier()
            return self._llm_classifier

        # Default: hybrid
        if self._hybrid_classifier is None:
            if self._llm_classifier is None:
                self._llm_classifier = LLMBasedClassifier()
            self._hybrid_classifier = HybridClassifier(
                pattern_classifier=self._pattern_classifier,
                llm_classifier=self._llm_classifier,
            )
        return self._hybrid_classifier


# Singleton accessor for convenience
def get_classifier(mode: str = "hybrid") -> QueryClassifier:
    """Get a query classifier instance.

    Args:
        mode: "fast", "accurate", or "hybrid" (default)
    """
    return ClassifierFactory().get_classifier(mode)
