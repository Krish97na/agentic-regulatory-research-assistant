"""Lightweight BM25 retrieval over ingested document chunks."""

from __future__ import annotations

import math
import re
from collections import Counter

from app.models import DocumentChunk, SearchResult

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    """Normalize text into lowercase alphanumeric tokens."""
    return [token.lower() for token in _TOKEN_RE.findall(text)]


def search_chunks(
    chunks: list[DocumentChunk],
    query: str,
    *,
    top_k: int = 5,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[SearchResult]:
    """Rank chunks using BM25 and return the highest-scoring matches.

    Scores are ranking signals, not probabilities or confidence estimates.
    Chunks with no lexical overlap with the query are omitted.
    """
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    if k1 <= 0:
        raise ValueError("k1 must be greater than zero")
    if not 0 <= b <= 1:
        raise ValueError("b must be between zero and one")

    query_terms = list(dict.fromkeys(tokenize(query)))
    if not query_terms or not chunks:
        return []

    tokenized_docs = [tokenize(chunk.content) for chunk in chunks]
    document_lengths = [len(tokens) for tokens in tokenized_docs]
    average_length = sum(document_lengths) / len(document_lengths)
    if average_length == 0:
        return []

    document_frequency: Counter[str] = Counter()
    term_frequencies: list[Counter[str]] = []
    for tokens in tokenized_docs:
        frequencies = Counter(tokens)
        term_frequencies.append(frequencies)
        document_frequency.update(frequencies.keys())

    results: list[tuple[int, SearchResult]] = []
    total_documents = len(chunks)

    for index, chunk in enumerate(chunks):
        frequencies = term_frequencies[index]
        doc_length = document_lengths[index]
        score = 0.0
        matched: list[str] = []

        for term in query_terms:
            frequency = frequencies.get(term, 0)
            if frequency == 0:
                continue
            matched.append(term)
            df = document_frequency[term]
            inverse_document_frequency = math.log(
                1 + (total_documents - df + 0.5) / (df + 0.5)
            )
            denominator = frequency + k1 * (
                1 - b + b * doc_length / average_length
            )
            score += inverse_document_frequency * (
                frequency * (k1 + 1) / denominator
            )

        if score > 0:
            results.append(
                (
                    index,
                    SearchResult(
                        chunk=chunk,
                        score=score,
                        matched_terms=tuple(matched),
                    ),
                )
            )

    results.sort(key=lambda item: (-item[1].score, item[0]))
    return [result for _, result in results[:top_k]]
