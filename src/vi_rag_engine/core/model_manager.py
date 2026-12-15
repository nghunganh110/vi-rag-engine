"""Singleton lazy loader for the BGE-M3 embedding model."""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


class ModelManager:
    _embed_model = None

    @classmethod
    def get_embed_model(cls):
        """Lazily load BGE-M3 once and reuse across requests."""
        if cls._embed_model is None:
            from FlagEmbedding import BGEM3FlagModel

            logger.info("Loading BGE-M3 embedding model for the first time...")
            use_fp16 = torch.cuda.is_available()
            cls._embed_model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=use_fp16)
            logger.info("BGE-M3 embedding model loaded successfully!")
        return cls._embed_model
