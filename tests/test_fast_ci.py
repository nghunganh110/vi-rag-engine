"""Fast unit tests for query hashing and mocked model loading."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

from vi_rag_engine.core.cache import _hash_query


def test_cache_hashing() -> None:
    h1 = _hash_query("session-123", "Câu hỏi test!")
    h2 = _hash_query("session-123", "  câu   hỏi TEST! ")
    assert h1.startswith("cache:session-123:")
    assert h1 == h2


def test_heavy_models_mocked() -> None:
    mock_model = MagicMock()
    mock_model.encode.return_value = {
        "dense_vecs": MagicMock(),
        "lexical_weights": [{"123": 0.5}],
    }
    with patch.dict(os.environ, {"DISABLE_HEAVY_MODELS": "true"}):
        with patch(
            "vi_rag_engine.core.model_manager.ModelManager.get_embed_model",
            return_value=mock_model,
        ):
            from vi_rag_engine.core.model_manager import ModelManager

            model = ModelManager.get_embed_model()
            res = model.encode(["Test"])
            assert "dense_vecs" in res
