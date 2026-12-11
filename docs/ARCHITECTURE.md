# Architecture

## Runtime flow

```text
Streamlit UI / FastAPI
        |
        v
Research service (run persistence + trace correlation)
        |
        v
LangGraph StateGraph
  1. plan
  2. retrieve (read-only research tool)
  3. generate (demo or OpenAI Responses API)
  4. evaluate citation/source-ID integrity
  5. human-review gate
        |
        +--> SQLAlchemy persistence (SQLite by default; PostgreSQL via DATABASE_URL)
        +--> local trace events, token/latency/cost fields
        +--> optional Langfuse export
```

## Components

- `app/ingestion.py`: heading-aware Markdown/TXT chunking and stable chunk IDs.
- `app/services/ingestion_service.py`: Markdown/TXT/PDF/DOCX extraction, content hash, metadata, UTC ingest time, persistence.
- `app/retrieval.py`: lexical BM25 ranking.
- `app/services/retrieval_service.py`: combines BM25 and optional semantic ranking using reciprocal-rank fusion.
- `app/services/embedding_service.py`: OpenAI embeddings, SQL-backed JSON-vector persistence and cosine similarity.
- `app/agent/tools.py`: allowlisted read-only corpus search and document metadata tools.
- `app/agent/workflow.py`: LangGraph state machine for planning, retrieval, generation, evaluation and review gating.
- `app/services/providers.py`: deterministic offline demo provider and optional OpenAI Responses API provider with bounded function calling.
- `app/services/evaluation.py`: citation-ID integrity checks and golden-query hit@k, MRR and precision@k evaluation.
- `app/services/observability.py`: local trace events, latency/token fields, configurable cost estimates and optional Langfuse v5 export.
- `app/database.py`: SQLAlchemy persistence; SQLite local, PostgreSQL through `DATABASE_URL`.
- `app/api/main.py`: FastAPI endpoints.
- `streamlit_app.py`: local research workbench.

## Agent and tool boundaries

The LangGraph workflow uses a bounded sequence of nodes. Retrieval tools are read-only and selected from a fixed allowlist. In OpenAI mode the model may request additional corpus searches or document metadata via function calling; application code validates the tool name and executes the tool. There are no tools for arbitrary shell access, code execution, external actions, or document modification.

Human review is represented as a persisted `awaiting_review` state. A reviewer can approve/reject through the UI or API. This MVP does not pause and resume a LangGraph checkpoint; the approval changes the persisted run state and creates an audit trace event.

## Evaluation limits

- Citation evaluation checks that cited source IDs exist among retrieved passages. It does not prove that the passage semantically supports the claim.
- The golden retrieval evaluator uses manually specified expected sections/terms and reports hit@k, MRR and precision@k. It is a small baseline, not a full IR benchmark.
- Demo-mode token counts are word-count estimates, not provider token usage. Embedding API usage is reported by the index-build response but is not yet included in per-run generation cost totals.
- Cost remains unknown unless the user configures current input/output per-million-token prices in `.env`. No price is invented.
- No LLM-as-judge score is produced by default.

## Security and production limitations

- Only read-only corpus tools are exposed to the model.
- Optional `APP_API_KEY` protects mutation/research endpoints as a simple shared key. This is development access control, not production user identity, RBAC, or enterprise SSO.
- Human approval is recorded with reviewer name/comment, but reviewer identity is not independently authenticated unless deployed behind a trusted identity provider.
- Do not upload confidential, personal, export-controlled or licensed material without reviewing the deployment's data handling and provider terms.
- Use authoritative regulatory sources and verify effective dates, versions and applicability. This application does not provide legal advice or determine compliance.
