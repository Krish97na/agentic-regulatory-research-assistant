"""Small, typed data models used by the research assistant."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentChunk:
    """A traceable passage extracted from a source document."""

    chunk_id: str
    document_id: str
    source_name: str
    document_title: str
    section: str
    chunk_index: int
    content: str

    @property
    def citation(self) -> str:
        """Return a human-readable source reference for this passage."""
        return (
            f"{self.document_title} — {self.section} "
            f"[{self.source_name}, chunk {self.chunk_index}]"
        )


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk and its lexical relevance score."""

    chunk: DocumentChunk
    score: float
    matched_terms: tuple[str, ...]
