"""Async Redis caching helpers for session upload status and query responses."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from vi_rag_engine.core.config import settings

_redis_client: Any | None = None


def _get_redis() -> Any:
    """Lazily initialize the async Redis client on first use."""
    global _redis_client
    if _redis_client is None:
        import redis.asyncio as redis

        _redis_client = redis.from_url(
            settings.REDIS_URL, encoding="utf-8", decode_responses=True
        )
    return _redis_client


def _hash_query(session_id: str, query: str) -> str:
    clean_query = " ".join(query.lower().split())
    query_hash = hashlib.md5(clean_query.encode()).hexdigest()
    return f"cache:{session_id}:{query_hash}"


async def set_upload_status(session_id: str, status: str, expire_seconds: int = 3600) -> None:
    """Save file processing status (auto-expires after 1 hour by default)."""
    await _get_redis().set(f"status:{session_id}", status, ex=expire_seconds)


async def get_upload_status(session_id: str) -> str:
    status = await _get_redis().get(f"status:{session_id}")
    return status or "Không tìm thấy phiên xử lý."


async def clear_session_data(session_id: str) -> None:
    await _get_redis().delete(f"status:{session_id}")


async def get_cached_response(session_id: str, query: str) -> Any | None:
    """Return cached answer payload if the exact query was already answered in this session."""
    key = _hash_query(session_id, query)
    cached_data = await _get_redis().get(key)
    return json.loads(cached_data) if cached_data else None


async def set_cached_response(
    session_id: str,
    query: str,
    sources: list[dict[str, Any]],
    answer: str,
    expire_seconds: int = 3600,
) -> None:
    key = _hash_query(session_id, query)
    payload = json.dumps({"sources": sources, "answer": answer}, ensure_ascii=False)
    await _get_redis().set(key, payload, ex=expire_seconds)
