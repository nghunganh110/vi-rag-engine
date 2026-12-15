# vi-rag-engine

Production-oriented **Vietnamese Retrieval-Augmented Generation (RAG)** system built with **FastAPI**, **Streamlit**, **Qdrant** (dense + sparse hybrid search with RRF), **BGE-M3** & **BGE-Reranker-v2-M3**, **Redis** exact-match caching, **Ollama** (`Qwen2.5:7b-instruct`), and an **LLM-as-a-Judge** evaluation pipeline with automated Root Cause Analysis.

## Project Structure

```text
vi-rag-engine/
├── docker-compose.yaml            # Qdrant + Redis services
├── data/                          # Evaluation dataset (`rag_evaluation_dataset.jsonl`)
├── docs/                          # Architecture diagram & evaluation plots
├── scripts/                       # Standalone ingestion & CLI query scripts
├── src/vi_rag_engine/
│   ├── api/                       # Async FastAPI app & routers (`/chat`, `/document`)
│   ├── core/                      # Settings, lazy Redis cache, singleton ModelManager
│   ├── ingestion/                 # Structural PDF chunker (`underthesea`) & Qdrant vector store
│   ├── retrieval/                 # Query expansion, RRF hybrid search, reranking, diversity filter
│   ├── generation/                # Prompt builder with truncation guard & Ollama streaming
│   ├── evaluation/                # Semantic retrieval metrics + Gemini LLM Judge + RCA
│   ├── ui/                        # Streamlit chat & upload UI
│   └── utils/                     # Vietnamese text cleaning & word segmentation
└── tests/                         # Fast unit tests for chunking, retrieval, caching, generation
```

## Quick Start

```bash
# Start Qdrant & Redis
docker compose up -d

# Start FastAPI backend
PYTHONPATH=src uvicorn vi_rag_engine.api.main:app --host 0.0.0.0 --port 8000

# Start Streamlit UI
PYTHONPATH=src streamlit run src/vi_rag_engine/ui/streamlit_app.py

# Run unit tests
pytest -v
```
