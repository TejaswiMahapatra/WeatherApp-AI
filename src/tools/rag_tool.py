"""RAG tool for PDF document Q&A using Qdrant with semantic search + LLM reranking."""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from src.services.vector_store import VectorStoreService
from src.services.embedding_service import EmbeddingService
from src.config import get_settings


RERANK_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a relevance scoring assistant. Given a user query and a document chunk,
score how relevant the chunk is to answering the query on a scale of 0-10.

Scoring guidelines:
- 10: Directly answers the query with specific information
- 7-9: Highly relevant, contains key information related to the query
- 4-6: Somewhat relevant, provides context but not direct answer
- 1-3: Marginally relevant, tangentially related
- 0: Not relevant at all

Respond with ONLY a JSON object in this format:
{{"score": <number>, "reason": "<brief explanation>"}}"""),
    ("human", """Query: {query}

Document chunk:
{content}

Score this chunk's relevance:""")
])


def _score_single_chunk(
    llm: ChatGoogleGenerativeAI,
    query: str,
    chunk: dict,
    chunk_index: int
) -> tuple[int, dict]:
    """Score a single chunk with LLM. Returns (index, scored_chunk) for ordering."""
    try:
        response = llm.invoke(
            RERANK_PROMPT.format_messages(
                query=query,
                content=chunk.get("content", "")[:1500]  # Limit content length
            )
        )

        # Parse the score from response
        result = json.loads(response.content)
        chunk["rerank_score"] = result.get("score", 0)
        chunk["rerank_reason"] = result.get("reason", "")

    except Exception:
        # If reranking fails, keep original score
        chunk["rerank_score"] = chunk.get("score", 0) * 10  # Scale to 0-10

    return (chunk_index, chunk)


def _rerank_with_llm(
    query: str,
    chunks: list[dict],
    top_k: int = 5,
    max_workers: int = 8
) -> list[dict]:
    """Use LLM to rerank retrieved chunks by relevance.

    Parallelizes LLM calls using ThreadPoolExecutor for significant speedup.
    With 8 chunks and max_workers=8, reduces latency from ~32s to ~4-5s.
    """
    settings = get_settings()

    # Use Google Gemini for reranking
    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
        temperature=0,
    )

    # Parallel LLM scoring using ThreadPoolExecutor
    reranked = [None] * len(chunks)  # Pre-allocate to maintain order

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all scoring tasks in parallel
        futures = {
            executor.submit(_score_single_chunk, llm, query, chunk.copy(), i): i
            for i, chunk in enumerate(chunks)
        }

        # Collect results as they complete
        for future in as_completed(futures):
            try:
                index, scored_chunk = future.result()
                reranked[index] = scored_chunk
            except Exception:
                # Fallback: use original chunk with scaled score
                original_index = futures[future]
                chunk = chunks[original_index].copy()
                chunk["rerank_score"] = chunk.get("score", 0) * 10
                reranked[original_index] = chunk

    # Filter out any None values (shouldn't happen but safety check)
    reranked = [c for c in reranked if c is not None]

    # Sort by rerank score (descending) and return top_k
    reranked.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
    return reranked[:top_k]


@tool
def search_documents(
    query: str,
    top_k: int = 5,
    use_reranking: bool = True
) -> str:
    """Search and retrieve relevant information from uploaded PDF documents.

    This tool uses a two-stage retrieval process:
    1. Semantic search using embeddings to find candidate chunks
    2. LLM-based reranking to score and sort by actual relevance

    Use this tool when the user asks questions about documents, PDFs,
    or any content that might be stored in the knowledge base.

    Args:
        query: The search query or question about the documents
        top_k: Number of relevant chunks to return (default: 5)
        use_reranking: Whether to use LLM reranking for better results (default: True)

    Returns:
        Relevant document chunks with source information and relevance scores
    """
    try:
        # Stage 1: Generate embedding for the query
        embedding_service = EmbeddingService()
        query_embedding = embedding_service.embed_query(query)

        # Stage 2: Semantic search - get more candidates than needed for reranking
        vector_service = VectorStoreService()
        candidates_k = top_k * 3 if use_reranking else top_k

        results = vector_service.semantic_search(
            query_embedding=query_embedding,
            top_k=candidates_k
        )

        if not results:
            return "No relevant information found in the documents. Please make sure documents have been uploaded."

        # Stage 3: Optional LLM reranking
        if use_reranking and len(results) > 0:
            results = _rerank_with_llm(query, results, top_k=top_k)

        # Format results
        formatted_results = []
        for i, result in enumerate(results, 1):
            source = result.get("source", "Unknown")
            content = result.get("content", "")
            vector_score = result.get("score", 0)
            page = result.get("page", "N/A")

            header = f"**Result {i}**"
            if use_reranking:
                rerank_score = result.get("rerank_score", 0)
                header += f" (Relevance: {rerank_score}/10)"
            else:
                header += f" (Similarity: {vector_score:.3f})"

            formatted_results.append(
                f"{header}\n"
                f"Source: {source} (Page: {page})\n"
                f"Content: {content}\n"
            )

        return "\n---\n".join(formatted_results)

    except Exception as e:
        return f"Error searching documents: {str(e)}"


@tool
def list_uploaded_documents() -> str:
    """List all documents that have been uploaded to the knowledge base.

    Use this tool when the user wants to know what documents are available
    or asks about the contents of the knowledge base.

    Returns:
        List of uploaded documents with metadata
    """
    try:
        vector_service = VectorStoreService()
        documents = vector_service.list_documents()

        if not documents:
            return "No documents have been uploaded yet."

        formatted_docs = ["**Uploaded Documents:**\n"]
        for i, doc in enumerate(documents, 1):
            name = doc.get("name", "Unknown")
            chunks = doc.get("chunk_count", 0)
            uploaded_at = doc.get("uploaded_at", "Unknown")
            formatted_docs.append(f"{i}. {name} ({chunks} chunks) - Uploaded: {uploaded_at}")

        return "\n".join(formatted_docs)

    except Exception as e:
        return f"Error listing documents: {str(e)}"


# Export for convenience
RAGTool = search_documents


def get_rag_tool():
    """Factory function to get RAG search tool."""
    return search_documents


def get_list_documents_tool():
    """Factory function to get list documents tool."""
    return list_uploaded_documents
