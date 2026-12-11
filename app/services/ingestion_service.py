"""Persist source documents and their traceable chunks."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from sqlalchemy import select
from app.config import ROOT, settings
from app.database import ChunkRow, DocumentRow, SessionLocal
from app.ingestion import ingest_text


def _metadata(text: str, filename: str) -> tuple[str, str, str]:
    title = Path(filename).stem.replace("_", " ").replace("-", " ")
    version = "unspecified"
    source_document_id = ""
    for line in text.splitlines()[:40]:
        stripped = line.strip()
        if stripped.startswith("# ") and title == Path(filename).stem.replace("_", " ").replace("-", " "):
            title = stripped[2:].strip()
        if stripped.lower().startswith("document id:"):
            source_document_id = stripped.split(":", 1)[1].strip()
        if stripped.lower().startswith("version:"):
            version = stripped.split(":", 1)[1].strip() or "unspecified"
    return title, version, source_document_id or "not-specified"


def _extract_text(content: bytes, filename: str, suffix: str) -> str:
    """Extract text while inserting page/heading markers where available."""
    if suffix in {".md", ".markdown", ".txt"}:
        try:
            return content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("Document is not valid UTF-8") from exc
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(BytesIO(content))
            pages = []
            for page_number, page in enumerate(reader.pages, start=1):
                page_text = (page.extract_text() or "").strip()
                if page_text:
                    pages.append(f"## Page {page_number}\n\n{page_text}")
            return f"# {Path(filename).stem.replace('_', ' ')}\n\n" + "\n\n".join(pages)
        except Exception as exc:
            raise ValueError(f"Could not extract PDF text: {type(exc).__name__}: {exc}") from exc
    if suffix == ".docx":
        try:
            from docx import Document as WordDocument
            document = WordDocument(BytesIO(content))
            lines = [f"# {Path(filename).stem.replace('_', ' ')}"]
            for paragraph in document.paragraphs:
                text = paragraph.text.strip()
                if not text:
                    continue
                style_name = getattr(paragraph.style, "name", "") or ""
                if style_name.startswith("Heading"):
                    try:
                        level = int(style_name.replace("Heading", "").strip())
                    except ValueError:
                        level = 2
                    lines.append(f"{'#' * max(2, min(level + 1, 6))} {text}")
                else:
                    lines.append(text)
            return "\n\n".join(lines)
        except Exception as exc:
            raise ValueError(f"Could not extract DOCX text: {type(exc).__name__}: {exc}") from exc
    raise ValueError(f"Unsupported file type: {suffix or '(no extension)'}")


def ingest_content(content: bytes, filename: str, source_path: str | None = None) -> tuple[str, int, bool]:
    suffix = Path(filename).suffix.lower()
    if suffix not in {".md", ".markdown", ".txt", ".pdf", ".docx"}:
        raise ValueError(f"Unsupported file type: {suffix or '(no extension)'}")
    if not content.strip():
        raise ValueError("Document is empty")
    text = _extract_text(content, filename, suffix)
    if not text.strip():
        raise ValueError("Document contains no extractable text")

    digest = hashlib.sha256(content).hexdigest()
    document_id = digest[:24]
    safe_name = Path(filename).name
    relative_path = source_path or f"uploaded/{safe_name}"
    chunks = ingest_text(text, safe_name, max_chars=settings.chunk_max_chars, overlap=settings.chunk_overlap)
    if not chunks:
        raise ValueError("Document contains no extractable text")
    title, version, source_document_id = _metadata(text, safe_name)

    with SessionLocal() as session:
        existing = session.get(DocumentRow, document_id)
        if existing:
            return document_id, 0, False
        row = DocumentRow(
            document_id=document_id,
            source_document_id=source_document_id,
            title=title,
            version=version,
            source_path=relative_path,
            format=suffix.lstrip("."),
            content_hash=digest,
            content=text,
            ingested_at=datetime.now(timezone.utc),
        )
        session.add(row)
        for chunk in chunks:
            session.add(ChunkRow(
                chunk_id=chunk.chunk_id,
                document_id=document_id,
                source_name=safe_name,
                document_title=title,
                section=chunk.section,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
            ))
        session.commit()
    return document_id, len(chunks), True


def ingest_directory(directory: Path | None = None) -> dict:
    source_dir = directory or (ROOT / "data" / "sample_docs")
    result = {"documents_added": 0, "chunks_added": 0, "errors": []}
    if not source_dir.exists() or not source_dir.is_dir():
        result["errors"].append(f"Document directory not found: {source_dir}")
        return result
    for path in sorted(source_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in {".md", ".markdown", ".txt", ".pdf", ".docx"}:
            try:
                document_id, chunk_count, added = ingest_content(path.read_bytes(), path.name, str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name)
                if added:
                    result["documents_added"] += 1
                    result["chunks_added"] += chunk_count
            except (OSError, ValueError) as exc:
                result["errors"].append(f"{path.name}: {exc}")
    return result


def list_documents() -> list[dict]:
    with SessionLocal() as session:
        rows = session.scalars(select(DocumentRow).order_by(DocumentRow.ingested_at.desc())).all()
        return [{"document_id": r.document_id, "source_document_id": r.source_document_id, "title": r.title, "version": r.version,
                 "source_path": r.source_path, "format": r.format,
                 "content_hash": r.content_hash, "ingested_at": r.ingested_at.isoformat()} for r in rows]
