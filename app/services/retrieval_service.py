"""Lexical BM25 retrieval with optional semantic-vector hybrid ranking."""
from sqlalchemy import select
from app.database import ChunkRow, DocumentRow, SessionLocal
from app.models import DocumentChunk
from app.retrieval import search_chunks
from app.services.embedding_service import semantic_scores


def retrieve(query: str, top_k: int = 5) -> list[dict]:
    with SessionLocal() as session:
        rows = session.execute(
            select(ChunkRow, DocumentRow.source_document_id).join(DocumentRow, ChunkRow.document_id == DocumentRow.document_id)
            .order_by(ChunkRow.document_id, ChunkRow.chunk_index)
        ).all()
        chunks = [DocumentChunk(
            chunk_id=row.chunk_id,
            document_id=row.document_id,
            source_name=row.source_name,
            document_title=row.document_title,
            section=row.section,
            chunk_index=row.chunk_index,
            content=row.content,
        ) for row, _source_document_id in rows]
        source_ids = {row.document_id: source_document_id for row, source_document_id in rows}
    if not chunks:
        return []

    lexical_results = search_chunks(chunks, query, top_k=max(top_k, len(chunks)))
    lexical_rank = {item.chunk.chunk_id: rank for rank, item in enumerate(lexical_results, start=1)}
    lexical_map = {item.chunk.chunk_id: item for item in lexical_results}

    semantic = semantic_scores(query)
    semantic_order = sorted(semantic.items(), key=lambda pair: pair[1], reverse=True)
    semantic_rank = {chunk_id: rank for rank, (chunk_id, _score) in enumerate(semantic_order, start=1)}
    chunk_map = {item.chunk_id: item for item in chunks}
    candidate_ids = set(lexical_rank) | set(semantic_rank)

    if semantic_rank:
        # Reciprocal-rank fusion avoids treating BM25 and cosine scores as if they shared a scale.
        fused = {
            chunk_id: (1 / (60 + lexical_rank[chunk_id]) if chunk_id in lexical_rank else 0)
                      + (1 / (60 + semantic_rank[chunk_id]) if chunk_id in semantic_rank else 0)
            for chunk_id in candidate_ids
        }
        ordered_ids = sorted(candidate_ids, key=lambda chunk_id: fused[chunk_id], reverse=True)[:top_k]
        mode = "hybrid_bm25_vector_rrf"
    else:
        ordered_ids = [item.chunk.chunk_id for item in lexical_results[:top_k]]
        fused = {chunk_id: (1 / (60 + lexical_rank[chunk_id])) for chunk_id in ordered_ids}
        mode = "bm25_lexical"

    output = []
    for index, chunk_id in enumerate(ordered_ids, start=1):
        chunk = chunk_map[chunk_id]
        lexical = lexical_map.get(chunk_id)
        output.append({
            "source_id": f"S{index}",
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "source_document_id": source_ids.get(chunk.document_id, "not-specified"),
            "source_name": chunk.source_name,
            "document_title": chunk.document_title,
            "section": chunk.section,
            "chunk_index": chunk.chunk_index,
            "content": chunk.content,
            "retrieval_score": round(fused.get(chunk_id, 0.0), 6),
            "retrieval_mode": mode,
            "bm25_matched_terms": list(lexical.matched_terms) if lexical else [],
            "semantic_similarity": round(semantic.get(chunk_id, 0.0), 6) if chunk_id in semantic else None,
        })
    return output
