"""Streamlit UI for Weather & Document RAG Agent.

This module implements the Streamlit chat interface:
- Chat-based interaction with the LangGraph agent
- PDF document upload and processing
- Real-time weather queries
- Document Q&A via RAG
- Memory-enabled conversations with context

Run with: streamlit run streamlit_app/app.py
"""

import sys
from pathlib import Path

# Add project root to Python path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import streamlit as st
from uuid import uuid4

from src.agents.graph import WeatherRAGAgent
from src.services.document_processor import DocumentProcessor
from src.evaluation.evaluator import setup_langsmith_tracing

# Initialize LangSmith tracing
setup_langsmith_tracing()

# Page configuration
st.set_page_config(
    page_title="WeatherApp AI",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .stApp {
        max-width: 1200px;
        margin: 0 auto;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #e3f2fd;
    }
    .assistant-message {
        background-color: #f5f5f5;
    }
    .sidebar-info {
        padding: 1rem;
        background-color: #f0f2f6;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .memory-badge {
        display: inline-block;
        padding: 0.2rem 0.5rem;
        background-color: #4CAF50;
        color: white;
        border-radius: 0.3rem;
        font-size: 0.8rem;
        margin-left: 0.5rem;
    }
    .memory-off {
        background-color: #9e9e9e;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize Streamlit session state variables."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid4())

    if "user_id" not in st.session_state:
        # Generate a persistent user ID (in production, use actual user auth)
        st.session_state.user_id = f"user_{st.session_state.session_id[:8]}"

    if "enable_memory" not in st.session_state:
        st.session_state.enable_memory = True

    if "agent" not in st.session_state:
        st.session_state.agent = WeatherRAGAgent(
            session_id=st.session_state.session_id,
            user_id=st.session_state.user_id,
            enable_memory=st.session_state.enable_memory,
        )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "document_processor" not in st.session_state:
        st.session_state.document_processor = DocumentProcessor()


def reinit_agent():
    """Reinitialize the agent with current settings."""
    st.session_state.agent = WeatherRAGAgent(
        session_id=st.session_state.session_id,
        user_id=st.session_state.user_id,
        enable_memory=st.session_state.enable_memory,
    )


def render_sidebar():
    """Render the sidebar with document upload and info."""
    with st.sidebar:
        st.title("🌤️ WeatherApp AI")
        st.markdown("---")

        # Session info with memory status
        memory_status = "ON" if st.session_state.enable_memory else "OFF"
        memory_class = "" if st.session_state.enable_memory else "memory-off"
        st.markdown(f"""
        <div class="sidebar-info">
            <strong>Session ID:</strong> <code>{st.session_state.session_id[:8]}...</code><br>
            <strong>User ID:</strong> <code>{st.session_state.user_id}</code><br>
            <strong>Memory:</strong> <span class="memory-badge {memory_class}">{memory_status}</span>
        </div>
        """, unsafe_allow_html=True)

        # Memory toggle
        enable_memory = st.toggle(
            "Enable Memory (mem0)",
            value=st.session_state.enable_memory,
            help="When enabled, the agent remembers context within the conversation and across sessions."
        )
        if enable_memory != st.session_state.enable_memory:
            st.session_state.enable_memory = enable_memory
            reinit_agent()
            st.rerun()

        # Capabilities
        st.subheader("📋 Capabilities")
        st.markdown("""
        - 🌡️ **Weather**: Ask about weather in any city
        - 📄 **Documents**: Upload PDFs and ask questions
        - 💬 **Chat**: General conversation with memory
        - 🧠 **Context**: Remembers previous messages
        """)

        st.markdown("---")

        # Document upload section
        st.subheader("📤 Upload Documents")
        uploaded_file = st.file_uploader(
            "Upload a PDF document",
            type=["pdf"],
            help="Upload PDF documents to ask questions about their content"
        )

        if uploaded_file is not None:
            if st.button("Process Document", type="primary"):
                with st.spinner("Processing document..."):
                    try:
                        result = st.session_state.document_processor.process_and_index(
                            file_content=uploaded_file.read(),
                            filename=uploaded_file.name,
                            session_id=st.session_state.session_id,
                        )
                        st.success(f"✅ Processed: {result['filename']}")
                        st.info(f"Pages: {result['pages']} | Chunks: {result['chunks']}")
                    except Exception as e:
                        st.error(f"Error processing document: {str(e)}")

        st.markdown("---")

        # Document list
        st.subheader("📚 Indexed Documents")
        try:
            documents = st.session_state.document_processor.list_indexed_documents()
            if documents:
                for doc in documents:
                    st.markdown(f"- **{doc['name']}** ({doc['chunk_count']} chunks)")
            else:
                st.info("No documents indexed yet")
        except Exception:
            st.info("No documents indexed yet")

        st.markdown("---")

        # Memory management section
        st.subheader("🧠 Memory Management")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ Clear Chat"):
                st.session_state.messages = []
                st.session_state.agent.reset()
                st.rerun()

        with col2:
            if st.button("🔄 Reset All"):
                st.session_state.messages = []
                st.session_state.agent.reset_all()
                st.success("Cleared chat and memory!")
                st.rerun()

        # Show memory count if enabled
        if st.session_state.enable_memory:
            try:
                memories = st.session_state.agent.get_memories()
                memory_count = len(memories) if memories else 0
                st.caption(f"Stored memories: {memory_count}")
            except Exception:
                st.caption("Stored memories: N/A")

        st.markdown("---")

        # Example queries
        st.subheader("💡 Example Queries")
        examples = [
            "What's the weather in Tokyo?",
            "How about New York?",  # Follow-up to show context
            "What documents are available?",
            "Summarize the uploaded document",
        ]
        for example in examples:
            if st.button(example, key=f"example_{example}"):
                st.session_state.pending_query = example
                st.rerun()


def render_chat():
    """Render the main chat interface."""
    st.title("💬 Chat with WeatherApp AI")

    # Show memory status
    if st.session_state.enable_memory:
        st.caption("🧠 Memory enabled - I remember our conversation context!")
    else:
        st.caption("💭 Memory disabled - Each message is independent")

    st.markdown("Ask me about the weather or your uploaded documents!")

    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Handle pending query from sidebar
    if hasattr(st.session_state, "pending_query") and st.session_state.pending_query:
        query = st.session_state.pending_query
        st.session_state.pending_query = None
        process_query(query)

    # Chat input
    if prompt := st.chat_input("Ask about weather or documents..."):
        process_query(prompt)


def process_query(query: str):
    """Process a user query and get agent response."""
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": query})

    # Display user message
    with st.chat_message("user"):
        st.markdown(query)

    # Get agent response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = st.session_state.agent.query(query)
                st.markdown(response)

                # Add assistant message to history
                st.session_state.messages.append({"role": "assistant", "content": response})

            except Exception as e:
                error_msg = f"Sorry, I encountered an error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})


def main():
    """Main application entry point."""
    init_session_state()
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()
