"""State definitions for LangGraph agent."""

from typing import Annotated, Any, Literal, TypedDict
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State schema for the Weather/RAG agent graph.

    This state is passed between nodes in the LangGraph.

    Attributes:
        messages: Conversation history with user and assistant messages
        query_type: Classified type of the user query (weather/document/general)
        query_analysis: Detailed analysis from HybridClassifier for downstream nodes
        current_query: The current user query being processed
        tool_results: Results from tool executions
        final_response: The final response to return to the user
        session_id: Optional session identifier for conversation tracking
        user_id: User identifier for memory storage
        conversation_context: Recent conversation context string
        memory_context: Relevant memories from previous sessions
    """

    # Messages use the add_messages reducer to append new messages
    messages: Annotated[list, add_messages]

    # Query classification
    query_type: Literal["weather", "document", "general", "unknown"]

    # Detailed query analysis from HybridClassifier (avoids redundant LLM calls)
    query_analysis: dict[str, Any]

    # Current query being processed
    current_query: str

    # Tool execution results
    tool_results: str

    # Final response
    final_response: str

    # Session tracking
    session_id: str

    # User identification for memory
    user_id: str

    # Conversation context from current session
    conversation_context: str

    # Memory context from previous interactions
    memory_context: str
