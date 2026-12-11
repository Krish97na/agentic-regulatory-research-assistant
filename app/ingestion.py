"""Markdown/text ingestion and structure-aware chunking."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from app.models import DocumentChunk

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def _split_long_paragraph(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split an oversized paragraph into bounded, overlapping windows."""
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be >= 0 and smaller than max_chars")

    if len(text) <= max_chars:
        return [text]

    step = max_chars - overlap
    parts: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        parts.append(text[start:end].strip())
        if end == len(text):
            break
        start += step
    return [part for part in parts if part]


def ingest_text(
    text: str,
    source_name: str,
    *,
    max_chars: int = 1200,
    overlap: int = 150,
) -> list[DocumentChunk]:
    """Convert Markdown/plain text into chunks while retaining headings.

    The first level-one heading is treated as the document title. Subsequent
    headings establish section context. Paragraphs are grouped up to
    ``max_chars``; oversized paragraphs are split with character overlap.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not source_name or not source_name.strip():
        raise ValueError("source_name must not be empty")
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be >= 0 and smaller than max_chars")

    source = Path(source_name).name
    document_identity = f"{source}\0{text}"
    document_id = hashlib.sha256(document_identity.encode("utf-8")).hexdigest()[:16]
    document_title = Path(source).stem.replace("_", " ").replace("-", " ")

    heading_stack: list[tuple[int, str]] = []
    chunks: list[DocumentChunk] = []
    paragraph_buffer: list[str] = []
    current_section = "Introduction"

    def add_chunk(content: str, section: str) -> None:
        cleaned = content.strip()
        if not cleaned:
            return
        chunk_index = len(chunks) + 1
        identity = f"{document_id}\0{chunk_index}\0{section}\0{cleaned}"
        chunk_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                document_id=document_id,
                source_name=source,
                document_title=document_title,
                section=section,
                chunk_index=chunk_index,
                content=cleaned,
            )
        )

    def flush_paragraphs(section: str) -> None:
        if not paragraph_buffer:
            return
        combined = "\n\n".join(paragraph_buffer).strip()
        paragraph_buffer.clear()
        if len(combined) <= max_chars:
            add_chunk(combined, section)
        else:
            for part in _split_long_paragraph(combined, max_chars, overlap):
                add_chunk(part, section)

    for raw_line in text.splitlines():
        line = raw_line.strip()
        heading_match = _HEADING_RE.match(line)

        if heading_match:
            flush_paragraphs(current_section)
            level = len(heading_match.group(1))
            heading_text = heading_match.group(2).strip()

            if level == 1 and not chunks and not paragraph_buffer:
                document_title = heading_text
                heading_stack = []
                current_section = "Introduction"
                continue

            heading_stack = [item for item in heading_stack if item[0] < level]
            heading_stack.append((level, heading_text))
            current_section = " > ".join(item[1] for item in heading_stack)
            continue

        if not line:
            flush_paragraphs(current_section)
            continue

        candidate = "\n\n".join(paragraph_buffer + [line])
        if paragraph_buffer and len(candidate) > max_chars:
            flush_paragraphs(current_section)
        if len(line) > max_chars:
            flush_paragraphs(current_section)
            for part in _split_long_paragraph(line, max_chars, overlap):
                add_chunk(part, current_section)
        else:
            paragraph_buffer.append(line)

    flush_paragraphs(current_section)
    return chunks


def ingest_file(
    path: str | Path,
    *,
    max_chars: int = 1200,
    overlap: int = 150,
) -> list[DocumentChunk]:
    """Read a UTF-8 Markdown or text file and return its chunks."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix not in {".md", ".markdown", ".txt"}:
        raise ValueError(f"Unsupported file type: {suffix or '(no extension)'}")

    try:
        content = file_path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise
    except UnicodeDecodeError as exc:
        raise ValueError(f"File is not valid UTF-8 text: {file_path.name}") from exc

    if not content.strip():
        raise ValueError(f"Document is empty: {file_path.name}")

    return ingest_text(
        content,
        file_path.name,
        max_chars=max_chars,
        overlap=overlap,
    )
