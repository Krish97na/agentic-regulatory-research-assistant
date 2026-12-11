"""Optional OpenAI embeddings and a portable SQL-backed vector index.

Vectors are persisted as JSON for SQLite/PostgreSQL portability. Similarities are
computed in Python, which is appropriate for a small portfolio corpus, not a
large production index. A pgvector backend is a future scale-out option.
"""
from __future__ import annotations

import json
import math
from sqlalchemy import select
from app.config import settings
from app.database import ChunkRow, EmbeddingRow, SessionLocal


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def _client():
    if not settings.openai_api_key:
        raise RuntimeError("Embedding generation requires OPENAI_API_KEY")
    from openai import OpenAI
    return OpenAI(api_key=settings.openai_api_key)


def build_embedding_index(batch_size: int = 64) -> dict:
    if settings.embedding_provider != "openai":
        raise RuntimeError("Set EMBEDDING_PROVIDER=openai to enable semantic embeddings")
    if not 1 <= batch_size <= 128:
        raise ValueError("batch_size must be between 1 and 128")
    with SessionLocal() as session:
        chunks = session.scalars(select(ChunkRow).order_by(ChunkRow.document_id, ChunkRow.chunk_index)).all()
        existing = set(session.scalars(select(EmbeddingRow.chunk_id).where(EmbeddingRow.embedding_model == settings.embedding_model)).all())
    pending = [chunk for chunk in chunks if chunk.chunk_id not in existing]
    if not pending:
        return {"embedded_chunks": 0, "already_indexed": len(chunks), "model": settings.embedding_model, "input_tokens": 0}
    client = _client()
    embedded = 0
    total_tokens = 0
    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        response = client.embeddings.create(model=settings.embedding_model, input=[item.content for item in batch])
        total_tokens += getattr(getattr(response, "usage", None), "prompt_tokens", 0)
        with SessionLocal() as session:
            for item in response.data:
                chunk = batch[item.index]
                vector = item.embedding
                session.merge(EmbeddingRow(
                    chunk_id=chunk.chunk_id,
                    embedding_model=settings.embedding_model,
                    vector_json=json.dumps(vector),
                    dimensions=len(vector),
                ))
                embedded += 1
            session.commit()
    return {"embedded_chunks": embedded, "already_indexed": len(existing), "model": settings.embedding_model, "input_tokens": total_tokens}


def semantic_scores(query: str) -> dict[str, float]:
    if settings.embedding_provider != "openai" or not settings.openai_api_key:
        return {}
    with SessionLocal() as session:
        rows = session.scalars(select(EmbeddingRow).where(EmbeddingRow.embedding_model == settings.embedding_model)).all()
    if not rows:
        return {}
    response = _client().embeddings.create(model=settings.embedding_model, input=[query])
    query_vector = response.data[0].embedding
    scores: dict[str, float] = {}
    for row in rows:
        try:
            vector = json.loads(row.vector_json)
            scores[row.chunk_id] = cosine_similarity(query_vector, vector)
        except (ValueError, TypeError, json.JSONDecodeError):
            continue
    return scores
