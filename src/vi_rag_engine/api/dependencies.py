# src/api/dependencies.py
from fastapi import Request
from vi_rag_engine.retrieval.search_engine import RAGRetriever
from vi_rag_engine.generation.generator import RAGGenerator
from vi_rag_engine.ingestion.vector_store import VectorStoreManager
from vi_rag_engine.ingestion.pdf_loader import PDFIngestionPipeline


# dependency provider for retriever
def get_retriever(request: Request) -> RAGRetriever:
    return request.app.state.retriever


# dependency provider for generator
def get_generator(request: Request) -> RAGGenerator:
    return request.app.state.generator


# dependency provider for vector store
def get_vector_store(request: Request) -> VectorStoreManager:
    return request.app.state.vector_store


# dependency provider for pipeline
def get_pipeline(request: Request) -> PDFIngestionPipeline:
    return request.app.state.pipeline
