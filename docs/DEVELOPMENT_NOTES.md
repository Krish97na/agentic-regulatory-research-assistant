# Development notes

## Demo mode versus live model mode

The default `LLM_PROVIDER=demo` is a deterministic provider that returns retrieved evidence with explicit demo labelling. It validates the application workflow without requiring a model account. It is not generative AI and its token counts are word-count estimates.

`LLM_PROVIDER=openai` enables real text generation through the OpenAI Responses API. The model can call only the read-only tools declared by the application. Tool calls are executed in application code, returned to the model, and bounded to three tool rounds. Re-send system instructions on every continuation request; Responses API instructions are not inherited automatically through `previous_response_id`.

Embeddings are independently configured with `EMBEDDING_PROVIDER=openai`. The app can persist document vectors and use hybrid BM25/vector reciprocal-rank fusion. This is a simple SQL-backed JSON-vector store and cosine scan for small corpora. It is not an approximate-nearest-neighbour database and should be replaced with pgvector or a dedicated vector store as corpus size grows.

## Human review

A run marked `awaiting_review` is persisted. An authorized reviewer can approve/reject it via the API or UI. The action changes the run status and writes a trace event. This is a post-generation approval record; it is not a LangGraph checkpoint interrupt/resume. Do not treat the output as approved until the persisted review decision is `approved`.

## Cost and token accounting

Provider-reported generation token counts are retained when available. Model prices change and vary by model/account; cost is only estimated if both input/output USD per-million-token prices are explicitly configured. Embedding API usage is reported by the index-build response but is not yet incorporated into research-run token/cost totals. Demo token counts are estimates only.

## Security boundaries

The model's tool allowlist contains read-only corpus search and metadata lookup. API shared-key protection is optional and intended for local demos. Before public/multi-user deployment, add a real identity provider, role-based permissions, per-user audit identity, request rate limiting, upload size controls, database migration/backup procedures, secrets rotation and a security review.
