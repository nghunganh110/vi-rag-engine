"""Unit tests for Vietnamese accent removal, query expansion, and sparse normalization."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from vi_rag_engine.retrieval.search_engine import RAGRetriever, remove_accents


def test_remove_accents() -> None:
    text = "Cộng hòa xã hội chủ nghĩa Việt Nam"
    expected = "Cong hoa xa hoi chu nghia Viet Nam"
    assert remove_accents(text) == expected


def test_query_expansion_creates_variants() -> None:
    with (
        patch("vi_rag_engine.retrieval.search_engine.AsyncQdrantClient", return_value=MagicMock()),
        patch(
            "vi_rag_engine.retrieval.search_engine.ModelManager.get_embed_model",
            return_value=MagicMock(),
        ),
        patch("vi_rag_engine.retrieval.search_engine.CrossEncoder", return_value=MagicMock()),
    ):
        retriever = RAGRetriever()
        variants = retriever._expand_query("Luật Dân Sự")
        assert "Luật Dân Sự" in variants
        assert "luật dân sự" in variants
        assert "Luat Dan Su" in variants
        assert len(variants) == 3


def test_normalize_sparse() -> None:
    with (
        patch("vi_rag_engine.retrieval.search_engine.AsyncQdrantClient", return_value=MagicMock()),
        patch(
            "vi_rag_engine.retrieval.search_engine.ModelManager.get_embed_model",
            return_value=MagicMock(),
        ),
        patch("vi_rag_engine.retrieval.search_engine.CrossEncoder", return_value=MagicMock()),
    ):
        retriever = RAGRetriever()
        sparse_raw = {101: 5.0, 102: 10.0, 103: 2.5}
        assert retriever._normalize_sparse(sparse_raw) == {101: 0.5, 102: 1.0, 103: 0.25}
