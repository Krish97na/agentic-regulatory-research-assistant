"""Read-only tools exposed to the research workflow and LLM tool caller."""
from __future__ import annotations
from sqlalchemy import select
from app.database import DocumentRow, SessionLocal
from app.services.retrieval_service import retrieve


def search_regulatory_documents(query: str, top_k: int = 5) -> dict:
    """Search the local research corpus and return traceable source passages."""
    safe_top_k = max(1, min(int(top_k), 10))
    return {"query": query, "results": retrieve(query, top_k=safe_top_k)}


def get_document_metadata(document_id: str) -> dict:
    """Return provenance metadata for one ingested document."""
    with SessionLocal() as session:
        row = session.get(DocumentRow, document_id)
        if row is None:
            return {"found": False, "document_id": document_id}
        return {
            "found": True,
            "document_id": row.document_id,
            "title": row.title,
            "version": row.version,
            "source_path": row.source_path,
            "format": row.format,
            "content_hash": row.content_hash,
            "ingested_at": row.ingested_at.isoformat(),
        }


TOOL_REGISTRY = {
    "search_regulatory_documents": search_regulatory_documents,
    "get_document_metadata": get_document_metadata,
}


def execute_tool(name: str, arguments: dict) -> dict:
    if name not in TOOL_REGISTRY:
        raise ValueError(f"Tool is not permitted: {name}")
    return TOOL_REGISTRY[name](**arguments)
