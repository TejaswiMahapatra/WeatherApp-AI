# WeatherApp AI

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2.0+-green.svg)](https://github.com/langchain-ai/langgraph)
[![Tests](https://img.shields.io/badge/tests-170%2B%20passing-brightgreen.svg)](#testing)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[![Watch the Demo](https://img.shields.io/badge/YouTube-Demo-red?logo=youtube)](https://youtu.be/rqL7tEg8df0)

An AI-powered weather application using **LangChain**, **LangGraph**, and **LangSmith** that demonstrates embeddings, vector databases, RAG (Retrieval-Augmented Generation), and clean coding practices.

## Features

- **Real-time Weather Data**: Fetch weather information for any city using OpenWeatherMap API
- **Document RAG**: Upload PDFs and ask questions using semantic search with LLM reranking
- **Intelligent Routing**: LangGraph-based decision node with hybrid classification (pattern matching + LLM)
- **Weather Comparisons**: Compare weather across multiple cities with parallel API calls
- **Long-term Memory**: Session-based and cross-session memory using mem0 for contextual conversations
- **LangSmith Evaluation**: Comprehensive LLM response evaluation and tracing
- **A/B Testing Framework**: Compare different strategies (reranking, classification, chunk sizes)
- **Streamlit UI**: User-friendly chat interface with PDF upload and memory management

## Architecture

### LangGraph Agent Flow

```mermaid
graph TD
    A[User Query] --> B[Router Node]
    B --> C{Hybrid Classification}
    C -->|weather| D[Weather Node]
    C -->|document| E[RAG Node]
    C -->|general| F[General Node]
    D --> G[Response Node]
    E --> G
    F --> G
    G --> H[Final Response]

    D -.-> I[OpenWeatherMap API]
    E -.-> J[Qdrant Vector Search]
    E -.-> K[LLM Reranking]
```

### System Architecture

```mermaid
graph TB
    subgraph UI["Streamlit UI"]
        S[Chat Interface]
        U[Document Upload]
        M[Memory Controls]
    end

    subgraph Agent["LangGraph Agent"]
        R[Router Node<br/>Hybrid Classifier]
        W[Weather Node]
        RAG[RAG Node]
        GEN[General Node]
        RES[Response Node]
    end

    subgraph Services["Backend Services"]
        EMB[Embedding Service<br/>Google Gemini]
        VS[Vector Store<br/>Qdrant]
        SS[Storage Service<br/>MinIO]
        CS[Cache Service<br/>Redis]
        MS[Memory Service<br/>mem0]
        DP[Document Processor]
    end

    subgraph External["External APIs"]
        OW[OpenWeatherMap]
        GG[Google Gemini]
        LS[LangSmith]
    end

    S --> R
    U --> DP
    M --> MS

    R --> W
    R --> RAG
    R --> GEN

    W --> RES
    RAG --> RES
    GEN --> RES

    W --> OW
    RAG --> EMB
    RAG --> VS

    DP --> SS
    DP --> EMB
    DP --> VS

    EMB --> GG
    RES --> GG
    R --> GG

    Agent -.->|Tracing| LS
```

### RAG Pipeline

```mermaid
sequenceDiagram
    participant User
    participant Agent
    participant Embeddings
    participant Qdrant
    participant LLM

    User->>Agent: Upload PDF
    Agent->>Agent: Extract Text (pypdf)
    Agent->>Agent: Chunk Text (1000 chars, 200 overlap)
    Agent->>Embeddings: Generate Embeddings (Gemini)
    Embeddings-->>Agent: Vectors (768 dims)
    Agent->>Qdrant: Store Vectors + Metadata

    User->>Agent: Ask Question
    Agent->>Embeddings: Embed Query
    Embeddings-->>Agent: Query Vector
    Agent->>Qdrant: Semantic Search (Top 15)
    Qdrant-->>Agent: Candidate Chunks
    Agent->>LLM: Rerank Chunks (Score 0-10)
    LLM-->>Agent: Scored Chunks
    Agent->>LLM: Generate Response (Top 5)
    LLM-->>Agent: Answer
    Agent->>User: Response with Sources
```

## Project Structure

```text
weatherappAI/
├── src/
│   ├── agents/                  # LangGraph agent implementation
│   │   ├── graph.py             # StateGraph definition with WeatherRAGAgent class
│   │   ├── nodes.py             # Node functions (router, weather, rag, response)
│   │   ├── state.py             # AgentState TypedDict
│   │   └── strategies.py        # Hybrid classification strategies
│   ├── tools/                   # LangChain tools
│   │   ├── weather_tool.py      # OpenWeatherMap with multi-layer caching
│   │   └── rag_tool.py          # Document search with LLM reranking
│   ├── services/                # Backend services (Singleton pattern)
│   │   ├── embedding_service.py # Google Gemini embeddings
│   │   ├── vector_store.py      # Qdrant operations
│   │   ├── storage_service.py   # MinIO file storage
│   │   ├── cache_service.py     # Redis caching with decorators
│   │   ├── memory_service.py    # mem0 long-term memory
│   │   └── document_processor.py# PDF processing pipeline
│   ├── evaluation/              # LangSmith evaluation
│   │   ├── evaluator.py         # Custom evaluators and datasets
│   │   └── ab_testing.py        # A/B testing framework
│   └── config.py                # Pydantic settings management
├── streamlit_app/               # Streamlit UI
│   └── app.py                   # Chat interface with document upload
├── scripts/                     # CLI utilities
│   └── ingest_documents.py      # Batch document ingestion
├── tests/                       # Test suite (170+ tests)
│   ├── unit/                    # Unit tests
│   │   ├── test_weather_tool.py
│   │   ├── test_rag_tool.py
│   │   ├── test_agent_nodes.py
│   │   ├── test_graph.py
│   │   ├── test_cache_service.py
│   │   ├── test_document_processor.py
│   │   ├── test_embedding_service.py
│   │   ├── test_evaluator.py
│   │   ├── test_ab_testing.py
│   │   └── test_memory_service.py
│   ├── integration/             # Integration tests
│   │   └── test_services.py
│   └── conftest.py              # Pytest fixtures
├── docs/                        # Documentation
│   ├── weather_guide.pdf        # Sample PDF for RAG testing
│   ├── weather_guide.md         # Source markdown
│   └── langsmith/               # LangSmith screenshots
├── pyproject.toml               # Project dependencies
├── docker-compose.yml           # Infrastructure services
├── langgraph.json               # LangGraph dev configuration
└── .env.example                 # Environment variables template
```

## Quick Start

### Prerequisites

- Python 3.10+
- Docker & Docker Compose
- Google AI API key (Gemini)
- OpenWeatherMap API key
- LangSmith API key (for evaluation)

### 1. Clone and Setup

```bash
cd weatherappAI

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e ".[dev]"
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your API keys
```

Required environment variables:

```env
# Google Gemini (Required)
GOOGLE_API_KEY=your_google_api_key
GEMINI_MODEL=gemini-2.0-flash
GEMINI_EMBEDDING_MODEL=models/text-embedding-004

# OpenWeatherMap (Required)
OPENWEATHERMAP_API_KEY=your_weather_api_key

# LangSmith (Required for evaluation)
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_key
LANGCHAIN_PROJECT=weatherapp-ai
```

Optional configuration (defaults work for local development):

```env
# Qdrant Configuration
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION_NAME=documents

# Redis Configuration
REDIS_URL=redis://localhost:6379/0
CACHE_TTL_SECONDS=3600

# MinIO Configuration
MINIO_ENDPOINT=localhost:9000
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin
MINIO_BUCKET=weatherapp-documents

# RAG Configuration
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K_RESULTS=5
```

### 3. Start Infrastructure

```bash
docker-compose up -d
```

This starts:

| Service | Port       | Purpose         |
| ------- | ---------- | --------------- |
| Qdrant  | 6333, 6334 | Vector database |
| Redis   | 6379       | Caching layer   |
| MinIO   | 9000, 9001 | File storage    |

### 4. Run the Application

**Streamlit UI (Recommended):**

```bash
streamlit run streamlit_app/app.py
```

**LangGraph Studio (optional):**

For graph visualization, you can use [LangGraph Studio](https://github.com/langchain-ai/langgraph-studio) desktop app, which provides a visual interface for debugging and testing your graph.

> **Note:** The `langgraph dev` CLI command has known dependency conflicts with protobuf versions. Use the desktop app or LangSmith for production deployments.

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/unit/test_weather_tool.py -v

# Run with verbose output
pytest -v --tb=short

# Run integration tests only
pytest tests/integration/ -v
```

### Test Coverage

The test suite includes **170+ passing tests** covering:

- **Unit Tests**: Weather tool, RAG tool, agent nodes, routing logic, A/B testing, memory service
- **Integration Tests**: Vector store, cache service, storage service
- **Fixtures**: Mock clients for Qdrant, Redis, MinIO, and external APIs

## Document Ingestion

Use the CLI to manage documents in the vector database:

```bash
# Ingest a single PDF
python -m scripts.ingest_documents --file docs/weather_guide.pdf

# Ingest all PDFs in a directory
python -m scripts.ingest_documents --directory data/documents/

# List all indexed documents
python -m scripts.ingest_documents --list

# Clear all documents (requires confirmation)
python -m scripts.ingest_documents --clear --confirm
```

## LangSmith Evaluation

Run the evaluation suite:

```bash
python -m src.evaluation.evaluator
```

This creates test datasets and runs evaluations for:

- **Response Relevance**: Checks if responses are meaningful (not empty/too short)
- **Answer Correctness**: Measures concept overlap with expected outputs

View results at: <https://smith.langchain.com>

## A/B Testing

The project includes a comprehensive A/B testing framework for comparing different strategies.

### Run A/B Tests

```bash
python -m src.evaluation.ab_testing
```

### Available A/B Tests

| Test                 | Variant A          | Variant B         | Metrics                          |
| -------------------- | ------------------ | ----------------- | -------------------------------- |
| RAG Reranking        | With LLM reranking | Without reranking | Keyword match, quality, latency  |
| Query Classification | Pattern-based      | LLM-based         | Accuracy, latency                |
| Chunk Size           | Small (500 chars)  | Large (1500 chars)| Keyword match, quality, latency  |

### A/B Test Scoring

The framework uses weighted composite scores:

**RAG Tests:**

- 40% Keyword Match (expected keywords in response)
- 40% Response Quality (length, no errors)
- 20% Speed (lower latency = better)

**Classification Tests:**

- 70% Accuracy (correct category classification)
- 30% Speed (lower latency = better)

### Example Output

```text
============================================================
A/B TEST RESULTS
============================================================
Timestamp: 2024-01-15T10:00:00
Total Examples: 8

Variant A: With Reranking
  - keyword_match: 0.7500
  - quality: 0.8500
  - latency: 1.2340

Variant B: Without Reranking
  - keyword_match: 0.5000
  - quality: 0.7000
  - latency: 0.4560

------------------------------------------------------------
WINNER: With Reranking
Improvement: 25.50%
============================================================
```

## LangGraph Decision Node

The router node uses a **Hybrid Classification** strategy:

```mermaid
graph TD
    Q[User Query] --> P{Pattern Matching}
    P -->|High Confidence| R[Route Directly]
    P -->|Low Confidence| L[LLM Classification]
    L --> R
    R --> |weather| W[weather_node]
    R --> |document| D[rag_node]
    R --> |general| G[general_node]
```

### Classification Strategy

1. **Fast Path (Pattern Matching)**: ~0ms
   - Regex patterns for weather keywords, cities, document terms
   - ~70% of queries resolved without LLM call

2. **Slow Path (LLM Classification)**: ~500ms
   - Used for ambiguous queries
   - Structured JSON output with query type and extracted entities

| Query Type | Examples                                                 | Handler        |
| ---------- | -------------------------------------------------------- | -------------- |
| `weather`  | "What's the weather in Tokyo?", "Is it cold in Paris?"   | `weather_node` |
| `document` | "Summarize the PDF", "Search the document for..."        | `rag_node`     |
| `general`  | "Hello", "What can you do?", "Thanks!"                   | `general_node` |

## RAG Pipeline Details

### Two-Stage Retrieval

```mermaid
graph TD
    Q[Query] --> E1[Generate Query Embedding]
    E1 --> S[Semantic Search<br/>Top 15 Candidates]
    S --> R[LLM Reranking<br/>Score 0-10]
    R --> T[Return Top 5]
```

1. **Stage 1: Semantic Search** - Vector similarity with Qdrant (cosine distance)
2. **Stage 2: LLM Reranking** - Gemini scores each chunk for relevance (parallel processing)

### Reranking Score Guide

| Score | Meaning                                  |
| ----- | ---------------------------------------- |
| 10    | Directly answers the query               |
| 7-9   | Highly relevant, contains key information|
| 4-6   | Somewhat relevant, provides context      |
| 1-3   | Marginally relevant                      |
| 0     | Not relevant                             |

### Document Processing Pipeline

1. **Upload**: PDF → MinIO storage (with metadata)
2. **Extract**: pypdf extracts text page-by-page
3. **Chunk**: RecursiveCharacterTextSplitter (1000 chars, 200 overlap)
4. **Embed**: Google Gemini text-embedding-004 (768 dimensions)
5. **Store**: Qdrant vector database with source/page metadata
6. **Cache**: Redis tracks processing status (1-hour TTL)

## Performance Optimizations

### Multi-layer Caching (Weather)

```text
L1: LRU Cache (in-process) → ~0ms
L2: Redis Cache (distributed) → ~5ms
L3: Memory Cache (fallback) → ~1ms
TTL: 5 minutes for weather data freshness
```

### Parallel Weather Comparisons

For queries like "coldest city in India":

- **Sequential**: 15 cities × 300ms = 4.5s
- **Parallel**: ThreadPoolExecutor → ~450ms (10x improvement)

### Hybrid Classification

- Pattern matching handles ~70% of queries instantly
- LLM fallback only for ambiguous cases
- Query analysis cached in state for downstream reuse

### Parallel LLM Reranking

- Chunks scored in parallel using ThreadPoolExecutor (8 workers)
- Reduces reranking latency significantly for large result sets

## Technologies

| Component       | Technology                                 |
| --------------- | ------------------------------------------ |
| Agent Framework | LangGraph 0.2.0+                           |
| LLM             | Google Gemini 2.0 Flash                    |
| Embeddings      | Google Gemini text-embedding-004 (768 dims)|
| Evaluation      | LangSmith                                  |
| Vector Database | Qdrant                                     |
| File Storage    | MinIO                                      |
| Caching         | Redis                                      |
| Long-term Memory| mem0                                       |
| UI              | Streamlit                                  |
| Testing         | pytest (170+ tests)                        |
| Code Quality    | ruff, mypy                                 |

## API Keys Setup

### Google AI (Gemini)

1. Go to <https://aistudio.google.com/apikey>
2. Create a new API key
3. Add to `.env` as `GOOGLE_API_KEY`

### OpenWeatherMap

1. Sign up at <https://openweathermap.org/api>
2. Get free API key (Current Weather Data)
3. Add to `.env` as `OPENWEATHERMAP_API_KEY`

### LangSmith

1. Sign up at <https://smith.langchain.com>
2. Create API key in Settings
3. Add to `.env` as `LANGCHAIN_API_KEY`

## Troubleshooting

### Services not starting

```bash
# Check Docker services status
docker-compose ps

# View logs for a specific service
docker-compose logs qdrant
docker-compose logs redis
docker-compose logs minio

# Restart all services
docker-compose down && docker-compose up -d
```

### Qdrant connection errors

- Ensure Qdrant is running: `docker-compose ps qdrant`
- Check port 6333 is not in use: `lsof -i :6333`
- Verify URL in `.env`: `QDRANT_URL=http://localhost:6333`

### Redis connection errors

- Ensure Redis is running: `docker-compose ps redis`
- Check port 6379 is not in use: `lsof -i :6379`
- Test connection: `redis-cli ping`

### MinIO connection errors

- Ensure MinIO is running: `docker-compose ps minio`
- Access MinIO console at <http://localhost:9001>
- Default credentials: `minioadmin` / `minioadmin`

### Import errors

```bash
# Ensure you're in the virtual environment
source venv/bin/activate

# Reinstall dependencies
pip install -e ".[dev]"
```

### LangSmith tracing not working

- Verify `LANGCHAIN_TRACING_V2=true` in `.env`
- Check `LANGCHAIN_API_KEY` is set correctly
- Ensure `LANGCHAIN_PROJECT` matches your project name

## License

MIT License

## Acknowledgments

- [LangChain](https://github.com/langchain-ai/langchain) for the LLM framework
- [LangGraph](https://github.com/langchain-ai/langgraph) for agent orchestration
- [LangSmith](https://smith.langchain.com) for evaluation and tracing
- [OpenWeatherMap](https://openweathermap.org/) for weather API
- [Qdrant](https://qdrant.tech/) for vector database
- [Google](https://ai.google.dev/) for Gemini API
