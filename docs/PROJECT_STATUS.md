# Project status

## Implemented in this release

- Markdown/TXT/PDF/DOCX ingestion, heading/page-aware chunking and traceable provenance.
- SHA-256 content hashes, document versions and UTC ingestion timestamps.
- SQLite/PostgreSQL persistence via SQLAlchemy.
- BM25 lexical retrieval and optional OpenAI embedding index with hybrid reciprocal-rank fusion.
- LangGraph plan/retrieve/generate/evaluate/review workflow.
- Deterministic offline provider.
- Optional OpenAI Responses API generation and bounded read-only function calling.
- Citation source-ID integrity checks and golden-query hit@k, MRR and precision@k evaluation.
- Human approval/rejection records and audit trace events.
- Local tracing, latency/token/cost fields and optional Langfuse export.
- Streamlit UI, FastAPI endpoints, Docker/Compose and CI workflow.

## Requires user configuration / external service

- Real LLM generation requires a valid provider API key and an enabled model.
- Semantic embeddings require `EMBEDDING_PROVIDER=openai` and an API key; embedding requests may incur charges.
- Langfuse dashboard export requires Langfuse project credentials and endpoint.
- PostgreSQL mode requires Docker Compose or a separate PostgreSQL server.
- Monetary estimates require correct model-specific generation token prices in `.env`.

## Not production-ready

- No enterprise identity provider, RBAC, SSO or independently verified reviewer identity.
- Human approval is persisted after a run; there is no LangGraph checkpoint pause/resume.
- SQL-backed JSON-vector similarity is a small-corpus implementation; pgvector indexing/ANN search is not included.
- Citation checks verify source identifiers, not semantic entailment.
- Golden-query evaluation is a small manually labelled benchmark, not a comprehensive RAG evaluation suite.
- No OCR for scanned PDFs, multi-tenant isolation, rate limiting, backup policy or security certification.
