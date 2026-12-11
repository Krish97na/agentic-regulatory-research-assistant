# Agentic Regulatory Research Assistant

**Full portfolio application · v1.0.0 · Local demo works without model credentials**

An evidence-first research application for exploring technical regulation and AI governance material. It combines document ingestion, traceable chunk retrieval, a LangGraph research workflow, optional OpenAI tool calling, deterministic evaluation checks, human review, API/UI access, and operational observability.

> **Honest scope:** The complete application infrastructure is implemented. In `LLM_PROVIDER=demo` mode, no language model is called: the workflow demonstrates orchestration, retrieval, traceability, evaluation checks and review using deterministic output. Set `LLM_PROVIDER=openai` and `OPENAI_API_KEY` to activate real model generation and bounded read-only function calling. The included sample document is fictional and must not be cited as legislation or a standard.

## Feature set

### Document and retrieval layer
- Markdown, UTF-8 TXT, PDF and DOCX ingestion (PDF citations retain page markers; DOCX headings are retained where available).
- Heading-aware chunking with configurable size and overlap.
- Document identifiers, versions, content hashes, ingestion timestamps and source provenance.
- Persistent storage through SQLAlchemy: SQLite by default, PostgreSQL supported through `DATABASE_URL`.
- BM25 lexical retrieval with document, section and chunk references.
- Optional OpenAI embedding index with persisted vectors and hybrid BM25/vector ranking (reciprocal-rank fusion).

### Agentic workflow
- LangGraph workflow stages: plan → retrieve → generate → evaluate → human-review gate.
- Read-only research tools: `search_regulatory_documents` and `get_document_metadata`.
- OpenAI Responses API provider with function calling and a bounded tool-call loop.
- Deterministic demo provider for offline use and repeatable demonstrations.
- Human approval/rejection recorded against a research run, reviewer and comment.
- Abstention-oriented instructions when evidence is unavailable; citations must use retrieved source IDs.

### Evaluation
- Citation source-ID integrity checks (known IDs vs unknown IDs).
- Answer/evidence presence checks and review metadata.
- Golden-query retrieval evaluation with expected-section labels, hit@k, MRR and precision@k.
- Evaluation results persisted for comparison.

### AI Operations and observability
- Per-run and per-stage trace events stored locally.
- Latency tracking for workflow stages and generation.
- Provider-reported token usage in OpenAI mode; word-count estimates clearly labelled in demo mode.
- Optional estimated cost calculation when current per-million-token prices are configured in `.env`.
- Optional Langfuse export using the current Python SDK observation API.
- Trace and operational summary endpoints and dashboard.

### Interfaces and delivery
- Streamlit research workbench.
- FastAPI backend and interactive OpenAPI docs.
- Dockerfile and Docker Compose with PostgreSQL.
- Automated tests and GitHub Actions CI.

## Quick start (macOS)

```bash
# 1. Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 3. Create local configuration
cp .env.example .env

# 4. Run automated tests
python -m pytest -v

# 5. Launch the Streamlit application
streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit, usually http://localhost:8501. The default provider is `demo`, so no API key or paid model access is required.

## Enable semantic retrieval and real OpenAI generation

The default is lexical BM25 retrieval. To add semantic retrieval, set the following in `.env` and restart the app:

```dotenv
EMBEDDING_PROVIDER=openai
EMBEDDING_MODEL=text-embedding-3-small
OPENAI_API_KEY=your_api_key
```

Open the Knowledge Base tab and choose **Build / update semantic embedding index**, or call `POST /api/index/embeddings`. The app stores embedding vectors in its SQL database and uses hybrid BM25/vector reciprocal-rank fusion when embeddings are available. The included portable JSON-vector implementation is intended for a small portfolio corpus; use a dedicated vector index such as pgvector for larger deployments. Embedding API usage may incur charges.

## Enable real OpenAI generation and tool calling

Edit `.env`:

```dotenv
LLM_PROVIDER=openai
OPENAI_API_KEY=your_api_key
OPENAI_MODEL=gpt-5
```

Restart the app. The OpenAI provider uses the Responses API and exposes two allowlisted, read-only functions to the model:

- `search_regulatory_documents(query, top_k)`
- `get_document_metadata(document_id)`

The model may request additional corpus searches. The application executes only registered tools and limits the tool-calling loop to three rounds. Review model availability and API pricing in your provider account before running; model calls may incur charges.

To estimate cost, configure the rates that apply to your actual model/provider:

```dotenv
COST_INPUT_USD_PER_1M=your_current_input_price
COST_OUTPUT_USD_PER_1M=your_current_output_price
```

Leave them blank when unknown. The application reports cost as unknown rather than inventing a rate.

## Optional Langfuse integration

Configure a Langfuse Cloud or self-hosted project in `.env`:

```dotenv
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

Local trace events remain stored in the application database even when Langfuse is not configured. Langfuse export is best-effort and does not block the research run.

## Run the FastAPI backend

```bash
uvicorn app.api.main:app --reload
```

API documentation: http://localhost:8000/docs

Key endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Health and provider status |
| GET | `/api/documents` | List indexed documents |
| POST | `/api/documents/ingest` | Upload and ingest documents |
| POST | `/api/research` | Execute a research workflow |
| GET | `/api/research/{run_id}` | Retrieve a stored run |
| POST | `/api/research/{run_id}/review` | Approve/reject a result |
| POST | `/api/evaluations/retrieval` | Run golden-query retrieval evaluation |
| GET | `/api/observability/summary` | Operational metrics summary |
| GET | `/api/traces` | Recent trace events |

If `APP_API_KEY` is configured, mutation/research endpoints require `X-API-Key`. This is a simple development shared-key control, not enterprise authentication or role-based access control.

## Run with Docker Compose (PostgreSQL)

```bash
cp .env.example .env
# Edit .env and set LLM_PROVIDER=demo (or configure OpenAI)
docker compose up --build
```

- Streamlit: http://localhost:8501
- FastAPI: http://localhost:8000/docs
- PostgreSQL is exposed only inside the Compose network.

For local SQLite development, use the regular Python quick start instead.

## Example research question

> What does the sample governance guide say about human oversight and the ability of supervisors to intervene?

The app returns retrieved passages with source IDs and a document/section locator. In demo mode it presents those passages without pretending that an LLM has interpreted them.

## Evaluation interpretation

The golden set reports hit@k, mean reciprocal rank and precision@k against manually labelled expected sections. It is a small baseline, not a comprehensive benchmark. Citation-integrity checks verify that cited IDs exist in the retrieved context; they do not prove that the cited text entails the claim. Stronger evaluation should add a larger reviewed dataset, nDCG, semantic faithfulness and citation-entailment assessment.

## Security, governance and limitations

- The model receives only read-only corpus tools; there is no shell, arbitrary code execution, external action or document mutation tool.
- Human review is a persisted post-generation gate. This version does not pause/resume a LangGraph checkpoint.
- `APP_API_KEY` is a development shared key. Add a real identity provider, authenticated reviewer identity, RBAC and secrets management before multi-user deployment.
- Uploaded content may be confidential or licensed. Review data-handling obligations before enabling an external LLM provider.
- Scanned image-only PDFs require OCR, which is not included. DOCX extraction focuses on paragraph text and heading styles; complex tables and layout may need additional parsing.
- Semantic retrieval is optional and requires an embedding API key. The portable JSON-vector store scans vectors in application code; pgvector indexing/approximate-nearest-neighbour search is a future scale-out extension.
- Model cost is calculated only when actual pricing rates are configured. Demo token counts are word-count estimates, not billed token counts.
- This project is research support, not legal advice or a compliance determination. Verify every finding against authoritative source documents, versions, effective dates and applicability.

## Repository structure

```text
app/
  agent/                 # LangGraph workflow and allowlisted tools
  api/                   # FastAPI backend
  services/              # Ingestion, retrieval, providers, evaluation, traces
  config.py              # Environment settings
  database.py            # SQLAlchemy models and sessions
  ingestion.py           # Heading-aware chunking
  retrieval.py           # BM25 retrieval
  models.py               # Chunk and result models
  schemas.py              # API schemas
data/
  sample_docs/            # Fictional demo corpus
  evaluation/             # Golden retrieval queries
docs/                     # Architecture and project notes
tests/                    # Automated tests
streamlit_app.py          # Research workbench
Dockerfile
docker-compose.yml
requirements.txt
```

## License

MIT. See `LICENSE`.
