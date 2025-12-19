"""LangGraph node functions for the Weather/RAG agent pipeline.

This module implements the decision-making nodes for the LangGraph agent:
1. Router Node - Classifies queries and routes to appropriate handler
2. Weather Node - Uses ReAct agent to handle complex weather queries
3. RAG Node - Retrieves and processes document information
4. Response Node - Generates final LLM response via LangChain

Uses Google Gemini for all LLM operations.
Following LangChain Academy patterns for LangGraph implementation.

Optimization Strategy :
- HybridClassifier: Pattern matching for fast path, LLM for complex queries
- Reduces router LLM calls by ~70% for common queries
- Strategy Pattern for clean separation of fast/accurate paths
"""

from typing import Literal, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from src.agents.state import AgentState
from src.agents.strategies import (
    QueryAnalysis,
    QueryComplexity,
    QueryType,
    get_classifier,
    PatternBasedClassifier,
)
from src.config import get_settings
from src.tools.weather_tool import get_weather
from src.tools.rag_tool import search_documents, list_uploaded_documents


# Predefined city lists for comparison queries
INDIA_MAJOR_CITIES = [
    "Leh", "Srinagar", "Shimla", "Manali", "Gangtok",
    "Darjeeling", "Dehradun", "Nainital", "Ooty",
    "Delhi", "Mumbai", "Bangalore", "Chennai", "Kolkata",
    "Hyderabad", "Jaipur", "Bhubaneswar", "Guwahati",
]


# ============================================================================
# Google Gemini LLM Setup via LangChain
# ============================================================================

# LLM instance cache for reuse
_llm_cache: dict[str, ChatGoogleGenerativeAI] = {}


def get_llm(temperature: float = 0.7) -> ChatGoogleGenerativeAI:
    """Create or retrieve cached LangChain ChatGoogleGenerativeAI LLM instance.

    Args:
        temperature: Model temperature (default 0.7)

    Returns:
        Configured ChatGoogleGenerativeAI model for the agent
    """
    cache_key = f"llm_{temperature}"
    if cache_key not in _llm_cache:
        settings = get_settings()
        _llm_cache[cache_key] = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=temperature,
        )
    return _llm_cache[cache_key]


def get_llm_with_tools() -> ChatGoogleGenerativeAI:
    """Create Gemini LLM with tools bound for function calling.

    Returns:
        ChatGoogleGenerativeAI with weather and RAG tools bound
    """
    llm = get_llm()
    tools = [get_weather, search_documents, list_uploaded_documents]
    return llm.bind_tools(tools)


# ============================================================================
# LangGraph Nodes
# ============================================================================

def router_node(state: AgentState) -> AgentState:
    """Router Node: Classifies user query and determines routing.

    This is the DECISION NODE that implements the assignment requirement:
    "Implement a LangGraph node that decides whether to call the weather API
    or fetch relevant information from the PDF."

    Uses HybridClassifier (Strategy Pattern) for optimized routing:
    - Fast path: Pattern matching for common queries (~0ms)
    - Slow path: LLM classification for ambiguous queries (~500ms)

    Classification logic:
    - "weather": Weather-related queries → Weather API
    - "document": Document/PDF queries → RAG retrieval
    - "general": General conversation → Direct LLM response

    Args:
        state: Current LangGraph state

    Returns:
        Updated state with query_type and query_analysis for conditional routing
    """
    query = state["current_query"]
    conversation_context = state.get("conversation_context", "")
    memory_context = state.get("memory_context", "")

    # Build context for classifier
    context = ""
    if conversation_context:
        context += f"Recent conversation:\n{conversation_context}\n"
    if memory_context:
        context += f"Memory:\n{memory_context}\n"

    # Use HybridClassifier - automatically chooses fast/slow path based on confidence
    classifier = get_classifier(mode="hybrid")
    analysis = classifier.classify(query, context)

    # Store analysis in state for downstream nodes to use
    return {
        **state,
        "query_type": analysis.query_type.value,
        "query_analysis": {
            "complexity": analysis.complexity.name,
            "extracted_city": analysis.extracted_city,
            "is_comparison": analysis.is_comparison,
            "comparison_type": analysis.comparison_type,
            "confidence": analysis.confidence,
        },
    }


def weather_node(state: AgentState) -> AgentState:
    """Weather Node: Handles weather queries using pre-computed analysis.

    Optimization: Uses query_analysis from router_node to avoid redundant LLM call.
    Only falls back to LLM extraction when city is not identified.

    Handles:
    1. Single city query → Fetch weather for one city
    2. Comparison query → Fetch weather for multiple cities and compare
    3. Follow-up query → Use context to determine the city

    Implements: "Fetch real-time weather data using the OpenWeatherMap API"

    Args:
        state: Current LangGraph state

    Returns:
        Updated state with weather data in tool_results
    """
    query = state["current_query"]
    conversation_context = state.get("conversation_context", "")
    memory_context = state.get("memory_context", "")

    # Get pre-computed analysis from router (avoids redundant LLM call)
    query_analysis = state.get("query_analysis", {})
    is_comparison = query_analysis.get("is_comparison", False)
    comparison_type = query_analysis.get("comparison_type")
    extracted_city = query_analysis.get("extracted_city")

    # Detect India comparison from query text
    query_lower = query.lower()
    is_india_comparison = is_comparison and ("india" in query_lower or "indian" in query_lower)

    if is_comparison:
        # Comparison query - fetch multiple cities IN PARALLEL for latency optimization
        cities = INDIA_MAJOR_CITIES if is_india_comparison else _get_comparison_cities()
        country_code = "IN" if is_india_comparison else None

        # Parallel fetch using ThreadPoolExecutor (reduces P99 latency significantly)
        weather_results = _fetch_weather_parallel(cities[:15], country_code)

        # Sort based on comparison type
        if comparison_type == "coldest":
            weather_results.sort(key=lambda x: x["temperature"])
            title = "Coldest Cities"
        elif comparison_type == "hottest":
            weather_results.sort(key=lambda x: x["temperature"], reverse=True)
            title = "Hottest Cities"
        else:
            weather_results.sort(key=lambda x: x["temperature"])
            title = "Weather Comparison"

        # Format results
        result_lines = [f"**{title}** (checked {len(weather_results)} cities)\n"]
        for i, data in enumerate(weather_results[:10], 1):
            result_lines.append(f"{i}. **{data['city']}**: {data['temperature']}°C")

        if weather_results:
            result_lines.append(f"\n**Winner: {weather_results[0]['city']} at {weather_results[0]['temperature']}°C**")
            result_lines.append(f"\nDetailed weather for {weather_results[0]['city']}:")
            result_lines.append(weather_results[0]["full_data"])

        tool_results = "\n".join(result_lines)

    else:
        # Single city query
        city = extracted_city

        # Fallback: try pattern extraction if not found
        if not city:
            city = _extract_city_from_query(query)

        # Last resort: LLM extraction (only if pattern fails)
        if not city:
            city = _extract_city_with_llm(query, conversation_context, memory_context)

        # Clean up city name
        city = city.replace('"', '').replace("'", "").strip()
        if not city or city.lower() in ["none", "null", "unknown"]:
            city = "London"

        # Fetch weather for single city
        tool_results = get_weather.invoke({
            "city": city,
            "country_code": None,
            "units": "metric",
        })

    return {
        **state,
        "tool_results": tool_results,
    }


def _get_comparison_cities() -> list[str]:
    """Get default cities for world comparison."""
    return [
        "London", "Paris", "Tokyo", "New York", "Sydney",
        "Moscow", "Dubai", "Singapore", "Toronto", "Berlin",
    ]


def _fetch_weather_parallel(
    cities: list[str],
    country_code: Optional[str] = None,
    max_workers: int = 10,
) -> list[dict]:
    """Fetch weather for multiple cities in parallel using ThreadPoolExecutor.

    This is a critical latency optimization for comparison queries:
    - Sequential: 15 cities × 300ms = 4.5s
    - Parallel (10 workers): ~450ms (10x improvement)

    Args:
        cities: List of city names to fetch weather for
        country_code: Optional country code for all cities
        max_workers: Maximum parallel threads (default 10)

    Returns:
        List of dicts with city, temperature, full_data for successful fetches
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def fetch_single(city: str) -> Optional[dict]:
        """Fetch weather for a single city with error handling."""
        try:
            result = get_weather.invoke({
                "city": city,
                "country_code": country_code,
                "units": "metric",
            })

            # Parse temperature from result string
            # Expected format includes "Temperature: X.X°C"
            import re
            temp_match = re.search(r'Temperature:\s*([-\d.]+)', result)
            if temp_match:
                temperature = float(temp_match.group(1))
                return {
                    "city": city,
                    "temperature": temperature,
                    "full_data": result,
                }
        except Exception:
            pass  # Skip failed cities silently
        return None

    weather_results = []

    # Use ThreadPoolExecutor for I/O-bound parallel execution
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_city = {
            executor.submit(fetch_single, city): city
            for city in cities
        }

        # Collect results as they complete
        for future in as_completed(future_to_city):
            result = future.result()
            if result:
                weather_results.append(result)

    return weather_results


def _extract_city_from_query(query: str) -> Optional[str]:
    """Extract city from query using pattern matching."""
    import re

    # Pattern for "weather in <City>" or "<City> weather"
    patterns = [
        r'\b(?:in|at|for|of)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b',
        r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+(?:weather|temperature|forecast)\b',
    ]

    for pattern in patterns:
        match = re.search(pattern, query, re.I)
        if match:
            return match.group(1).strip()

    # Check known cities
    query_lower = query.lower()
    known_cities = PatternBasedClassifier.KNOWN_CITIES
    for city in known_cities:
        if city in query_lower:
            return city.title()

    return None


def _extract_city_with_llm(query: str, conversation_context: str, memory_context: str) -> str:
    """Extract city using LLM as last resort."""
    llm = get_llm(temperature=0.1)

    context_section = ""
    if conversation_context:
        context_section += f"\nConversation context:\n{conversation_context}"
    if memory_context:
        context_section += f"\nMemory context:\n{memory_context}"

    prompt = f"""Extract the city name from this weather query.
{context_section}

Query: "{query}"

If no city is mentioned, use the most recent city from context.
If still unclear, use "London" as default.

Respond with ONLY the city name, nothing else."""

    response = llm.invoke(prompt)
    return response.content.strip()


def rag_node(state: AgentState) -> AgentState:
    """RAG Node: Retrieves relevant information from vector database.

    Implements: "Answer questions from a PDF document using RAG"

    Uses semantic search with LLM reranking to find relevant document chunks.

    Args:
        state: Current LangGraph state

    Returns:
        Updated state with retrieved document chunks in tool_results
    """
    query = state["current_query"].lower()

    # Check if listing documents - be more specific to avoid false matches
    # "list documents", "what documents are available", "show me the documents"
    # but NOT "summarize the uploaded document" or "explain the document"
    list_patterns = [
        "list document",
        "list the document",
        "what documents",
        "which documents",
        "show document",
        "show me document",
        "available document",
        "documents available",
    ]
    is_list_query = any(pattern in query for pattern in list_patterns)

    if is_list_query:
        result = list_uploaded_documents.invoke({})
    else:
        # Semantic search with LLM reranking for content queries
        # (summarize, explain, what is, tell me about, etc.)
        result = search_documents.invoke({
            "query": state["current_query"],
            "top_k": 5,
            "use_reranking": True,
        })

    return {
        **state,
        "tool_results": result,
    }


def general_node(state: AgentState) -> AgentState:
    """General Node: Handles general conversation without tools.

    Args:
        state: Current LangGraph state

    Returns:
        State with empty tool_results
    """
    return {
        **state,
        "tool_results": "",
    }


def response_node(state: AgentState) -> AgentState:
    """Response Node: Generates final response using LangChain + Google Gemini.

    Implements: "Process the fetched data using a Large Language Model (LLM) via LangChain"

    Synthesizes tool results into natural language response, using conversation
    context for coherent, contextual responses.

    Args:
        state: Current LangGraph state

    Returns:
        Updated state with final_response
    """
    llm = get_llm()
    query_type = state["query_type"]
    tool_results = state.get("tool_results", "")
    conversation_context = state.get("conversation_context", "")
    memory_context = state.get("memory_context", "")

    # Build context section
    context_section = ""
    if conversation_context:
        context_section += f"\n\nRecent conversation:\n{conversation_context}"
    if memory_context:
        context_section += f"\n\nRelevant memories from past sessions:\n{memory_context}"

    # Build context-aware prompt based on query type
    if query_type == "weather":
        prompt = f"""You are a weather assistant with memory of the conversation.
        Based on the weather data below, provide a helpful, conversational response.
        {context_section}

        User question: {state["current_query"]}

        Weather data:
        {tool_results}

        Instructions:
        - Provide a friendly, informative response
        - If this is a comparison query, highlight the winner clearly
        - If this is a follow-up question, acknowledge the context naturally
        - Keep the response concise but complete"""

    elif query_type == "document":
        prompt = f"""You are a document assistant with memory of the conversation.
        Based on the retrieved information below, answer the user's question accurately.
        {context_section}

        User question: {state["current_query"]}

        Retrieved information:
        {tool_results}

        If the information answers the question, provide a clear response.
        If not fully answered, explain what was found and what might be missing.
        Cite sources when available."""

    else:
        prompt = f"""You are a helpful AI assistant with two main capabilities:
        1. Get real-time weather for any city (including comparisons like "coldest city in India")
        2. Search and answer questions from uploaded PDF documents

        You have memory of this conversation and past interactions.
        {context_section}

        User message: {state["current_query"]}

        Respond helpfully. If the user seems to be following up on something,
        acknowledge the context. Mention your capabilities if relevant."""

    # Generate response via LangChain + Google Gemini
    response = llm.invoke(prompt)

    return {
        **state,
        "final_response": response.content,
    }


# ============================================================================
# Routing Function for Conditional Edges
# ============================================================================

def route_by_query_type(state: AgentState) -> Literal["weather_node", "rag_node", "general_node"]:
    """Conditional routing function for LangGraph edges.

    Determines which node to execute based on the classified query_type.

    Args:
        state: Current LangGraph state

    Returns:
        Name of the next node to execute
    """
    query_type = state.get("query_type", "general")

    if query_type == "weather":
        return "weather_node"
    elif query_type == "document":
        return "rag_node"
    else:
        return "general_node"
