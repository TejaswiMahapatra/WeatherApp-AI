"""LangGraph agent graph for Weather and RAG pipeline.

This module creates the StateGraph that implements the agentic pipeline:
1. Router node classifies the query
2. Conditional edges route to appropriate handler (weather/document/general)
3. Handler nodes execute tools
4. Response node generates final output

Implements the assignment requirement:
"Use LangGraph to implement an agentic pipeline with two functionalities"

Run with: langgraph dev --allow-blocking
"""

from typing import Optional
from uuid import uuid4
from langgraph.graph import StateGraph, END
from src.agents.state import AgentState
from src.agents.nodes import (
    router_node,
    weather_node,
    rag_node,
    general_node,
    response_node,
    route_by_query_type,
)
from src.services.memory_service import MemoryService, ConversationBuffer


def create_agent_graph() -> StateGraph:
    """Create the LangGraph StateGraph for the Weather/RAG agent.

    Graph Structure:
    ```
    START → router_node → [conditional routing]
                            ↓
                  ┌─────────┼─────────┐
                  ↓         ↓         ↓
            weather_node  rag_node  general_node
                  ↓         ↓         ↓
                  └─────────┼─────────┘
                            ↓
                      response_node
                            ↓
                           END
    ```

    Returns:
        Compiled StateGraph ready for invocation
    """
    # Create the graph with our state schema
    graph = StateGraph(AgentState)

    # Add nodes to the graph
    graph.add_node("router_node", router_node)
    graph.add_node("weather_node", weather_node)
    graph.add_node("rag_node", rag_node)
    graph.add_node("general_node", general_node)
    graph.add_node("response_node", response_node)

    # Set entry point
    graph.set_entry_point("router_node")

    # Add conditional edges from router based on query classification
    graph.add_conditional_edges(
        "router_node",
        route_by_query_type,
        {
            "weather_node": "weather_node",
            "rag_node": "rag_node",
            "general_node": "general_node",
        }
    )

    # All handler nodes lead to response node
    graph.add_edge("weather_node", "response_node")
    graph.add_edge("rag_node", "response_node")
    graph.add_edge("general_node", "response_node")

    # Response node leads to END
    graph.add_edge("response_node", END)

    # Compile the graph
    return graph.compile()


class WeatherRAGAgent:
    """High-level agent class wrapping the LangGraph pipeline with memory support.

    Provides:
    - Short-term conversation buffer for immediate context
    - Long-term memory via mem0 for cross-session recall
    - Semantic memory search for relevant past interactions
    """

    def __init__(
        self,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        enable_memory: bool = True,
    ):
        """Initialize the agent with memory support.

        Args:
            session_id: Optional session identifier
            user_id: Optional user identifier for memory storage
            enable_memory: Whether to enable mem0 long-term memory
        """
        self._graph = create_agent_graph()
        self._session_id = session_id or str(uuid4())
        self._user_id = user_id or f"user_{self._session_id[:8]}"
        self._messages: list = []

        # Initialize conversation buffer (always active)
        self._conversation_buffer = ConversationBuffer(max_messages=20)

        # Initialize mem0 memory service (optional)
        self._enable_memory = enable_memory
        self._memory_service: Optional[MemoryService] = None

        if enable_memory:
            try:
                self._memory_service = MemoryService()
            except Exception as e:
                print(f"Warning: Could not initialize mem0 memory: {e}")
                self._enable_memory = False

    @property
    def session_id(self) -> str:
        """Get the current session ID."""
        return self._session_id

    @property
    def user_id(self) -> str:
        """Get the current user ID."""
        return self._user_id

    def query(self, user_query: str) -> str:
        """Send a query to the agent and get a response.

        This method:
        1. Retrieves relevant memories from past sessions
        2. Includes recent conversation context
        3. Processes the query through the LangGraph pipeline
        4. Stores the interaction in memory

        Args:
            user_query: The user's question or message

        Returns:
            The agent's response string
        """
        # Get conversation context from buffer
        conversation_context = self._conversation_buffer.get_context_string(last_n=5)

        # Get memory context from mem0 (if enabled)
        memory_context = ""
        if self._enable_memory and self._memory_service:
            try:
                memory_context = self._memory_service.format_memories_for_context(
                    query=user_query,
                    user_id=self._user_id,
                    limit=3,
                )
            except Exception as e:
                print(f"Warning: Could not retrieve memories: {e}")

        # Build initial state with context
        initial_state: AgentState = {
            "messages": self._messages,
            "query_type": "unknown",
            "query_analysis": {},  # Populated by router_node
            "current_query": user_query,
            "tool_results": "",
            "final_response": "",
            "session_id": self._session_id,
            "user_id": self._user_id,
            "conversation_context": conversation_context,
            "memory_context": memory_context,
        }

        # Invoke the graph
        result = self._graph.invoke(initial_state)
        self._messages = result.get("messages", [])

        response = result.get("final_response", "I couldn't process your request.")

        # Update conversation buffer
        self._conversation_buffer.add_message("user", user_query)
        self._conversation_buffer.add_message("assistant", response)

        # Store in long-term memory (if enabled)
        if self._enable_memory and self._memory_service:
            try:
                self._memory_service.add_memory(
                    messages=[
                        {"role": "user", "content": user_query},
                        {"role": "assistant", "content": response},
                    ],
                    user_id=self._user_id,
                    session_id=self._session_id,
                )
            except Exception as e:
                print(f"Warning: Could not store memory: {e}")

        return response

    def get_conversation_history(self) -> list[dict]:
        """Get the current conversation buffer."""
        return self._conversation_buffer.get_messages()

    def get_memories(self) -> list[dict]:
        """Get all stored memories for this user."""
        if self._enable_memory and self._memory_service:
            return self._memory_service.get_all_memories(self._user_id)
        return []

    def search_memories(self, query: str, limit: int = 5) -> list[dict]:
        """Search memories for relevant past interactions.

        Args:
            query: Search query
            limit: Maximum results

        Returns:
            List of relevant memories
        """
        if self._enable_memory and self._memory_service:
            return self._memory_service.search_memories(query, self._user_id, limit)
        return []

    def clear_memories(self) -> bool:
        """Clear all stored memories for this user."""
        if self._enable_memory and self._memory_service:
            return self._memory_service.delete_all_memories(self._user_id)
        return False

    def reset(self) -> None:
        """Reset conversation history (keeps long-term memory)."""
        self._messages = []
        self._conversation_buffer.clear()

    def reset_all(self) -> None:
        """Reset both conversation and long-term memory."""
        self.reset()
        self.clear_memories()


# Export the compiled graph for langgraph dev
graph = create_agent_graph()
