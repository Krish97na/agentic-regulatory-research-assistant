"""Streamlit research workbench: ingest, search, agent research, review and observe."""
from __future__ import annotations
import json
from pathlib import Path
import streamlit as st
from app.database import init_db
from app.config import settings
from app.services.ingestion_service import ingest_content, ingest_directory, list_documents
from app.services.retrieval_service import retrieve
from app.services.research_service import run_research, get_run, review_run, list_traces
from app.services.observability import observability_summary
from app.services.evaluation import run_retrieval_evaluation
from app.services.embedding_service import build_embedding_index
from app.agent.workflow import LANGGRAPH_AVAILABLE

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Regulatory Research Assistant", page_icon="📚", layout="wide")
init_db()
if "seeded" not in st.session_state:
    ingest_directory()
    st.session_state.seeded = True

st.title("Regulatory Research Assistant")
st.caption("Evidence-first regulatory research · LangGraph workflow · Evaluation · Observability")

with st.sidebar:
    st.subheader("Runtime")
    st.write(f"Provider: **{settings.llm_provider}**")
    st.write(f"Model: **{settings.openai_model if settings.llm_provider == 'openai' else 'deterministic-demo-v1'}**")
    st.write(f"Workflow engine: **{'LangGraph' if LANGGRAPH_AVAILABLE else 'local test fallback'}**")
    if settings.llm_provider == "demo":
        st.info("Demo mode is active. The workflow, retrieval, evaluation and traces work without an API key. Answers are deterministic evidence summaries, not LLM output.")
    else:
        st.success("OpenAI provider selected. API calls may incur charges.")
    st.caption("Configure provider and secrets in .env, then restart the app.")
    if settings.embedding_provider == "openai":
        st.caption(f"Embedding model: {settings.embedding_model}")

tabs = st.tabs(["Research", "Knowledge base", "Evaluation", "Observability", "Run history"])

with tabs[0]:
    st.subheader("Ask a regulatory research question")
    question = st.text_area("Research question", placeholder="What evidence should an organisation retain for human oversight of a high-risk AI system?", height=100)
    col1, col2 = st.columns([1, 2])
    with col1:
        top_k = st.slider("Evidence passages", min_value=1, max_value=10, value=5)
    with col2:
        require_review = st.checkbox("Require human review before treating the result as approved", value=True)
    if st.button("Run research workflow", type="primary", disabled=len(question.strip()) < 5):
        with st.spinner("Running LangGraph research workflow..."):
            try:
                result = run_research(question, top_k, require_review)
                st.session_state.last_run = result["run_id"]
            except Exception as exc:
                st.error(f"Research failed: {type(exc).__name__}: {exc}")
                result = None
        if result:
            st.session_state.last_run = result["run_id"]
            state = "Awaiting human review" if result["status"] == "awaiting_review" else result["status"].title()
            st.success(f"Run {result['run_id']} — {state}")
            st.markdown("### Answer / evidence summary")
            if result["provider"] == "demo":
                st.info("DEMO MODE: no language model was called. This output shows the retrieval and citation workflow only.")
            st.markdown(result["answer"])
            with st.expander("Retrieved evidence and source provenance", expanded=True):
                for citation in result["citations"]:
                    st.markdown(f"**[{citation['source_id']}] {citation['document_title']} — {citation['section']}**")
                    st.caption(f"Source: {citation['source_name']} · Document ID: {citation['document_id']} · Chunk: {citation['chunk_id']} · BM25: {citation['retrieval_score']}")
                    st.write(citation["content"])
            with st.expander("Evaluation checks"):
                st.json(result["evaluation"])
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Latency", f"{result['latency_ms']:.1f} ms")
            col_b.metric("Input tokens", result["usage"]["input_tokens"])
            col_c.metric("Output tokens", result["usage"]["output_tokens"])
            st.caption(f"Estimated cost: {result['estimated_cost_usd'] if result['estimated_cost_usd'] is not None else 'Unknown (configure token rates)'}")
            if result["status"] == "awaiting_review":
                st.markdown("### Human review")
                reviewer = st.text_input("Reviewer identifier", key="reviewer")
                comment = st.text_area("Review comment", key="review_comment")
                a, b = st.columns(2)
                if a.button("Approve result", disabled=len(reviewer.strip()) < 2):
                    review_run(result["run_id"], "approved", reviewer, comment)
                    st.success("Research result approved and audit event recorded.")
                    st.rerun()
                if b.button("Reject result", disabled=len(reviewer.strip()) < 2):
                    review_run(result["run_id"], "rejected", reviewer, comment)
                    st.warning("Research result rejected and audit event recorded.")
                    st.rerun()
    elif "last_run" in st.session_state:
        previous = get_run(st.session_state.last_run)
        if previous:
            st.info(f"Last run: {previous['run_id']} — {previous['status']}")
            if previous["status"] == "awaiting_review":
                reviewer = st.text_input("Reviewer identifier", key="reviewer_existing")
                comment = st.text_area("Review comment", key="review_comment_existing")
                a, b = st.columns(2)
                if a.button("Approve pending result", disabled=len(reviewer.strip()) < 2):
                    review_run(previous["run_id"], "approved", reviewer, comment)
                    st.rerun()
                if b.button("Reject pending result", disabled=len(reviewer.strip()) < 2):
                    review_run(previous["run_id"], "rejected", reviewer, comment)
                    st.rerun()

with tabs[1]:
    st.subheader("Knowledge base")
    documents = list_documents()
    st.metric("Indexed source documents", len(documents))
    if settings.embedding_provider == "openai":
        if st.button("Build / update semantic embedding index"):
            with st.spinner("Generating and storing document embeddings (provider charges may apply)..."):
                try:
                    result = build_embedding_index()
                    st.success(f"Embedded {result['embedded_chunks']} chunks. Model: {result['model']}; input tokens: {result['input_tokens']}.")
                except Exception as exc:
                    st.error(f"Embedding indexing failed: {type(exc).__name__}: {exc}")
    else:
        st.caption("Semantic retrieval is disabled. Set EMBEDDING_PROVIDER=openai and OPENAI_API_KEY to enable hybrid BM25 + vector retrieval.")
    if documents:
        st.dataframe(documents, use_container_width=True, hide_index=True)
    uploads = st.file_uploader("Upload Markdown or text documents", type=["md", "markdown", "txt", "pdf", "docx"], accept_multiple_files=True)
    if st.button("Ingest uploaded documents", disabled=not uploads):
        added = chunks = 0
        errors = []
        for upload in uploads or []:
            try:
                _, chunk_count, was_added = ingest_content(upload.getvalue(), upload.name)
                if was_added:
                    added += 1
                    chunks += chunk_count
            except (ValueError, OSError) as exc:
                errors.append(f"{upload.name}: {exc}")
        st.success(f"Added {added} document(s) and {chunks} chunks.")
        for error in errors:
            st.error(error)
        st.rerun()
    st.markdown("#### Direct evidence search")
    search_query = st.text_input("Search indexed passages", key="direct_search")
    if search_query:
        results = retrieve(search_query, top_k=5)
        if not results:
            st.warning("No lexical matches. Try terms appearing in the document text.")
        for result in results:
            with st.container(border=True):
                st.markdown(f"**[{result['source_id']}] {result['document_title']} — {result['section']}**")
                st.caption(f"{result['source_name']} · Score: {result['retrieval_score']} · Mode: {result['retrieval_mode']}")
                st.write(result["content"])

with tabs[2]:
    st.subheader("Retrieval evaluation")
    st.write("Run a small, version-controlled golden query set against the indexed corpus.")
    if st.button("Run retrieval evaluation", type="primary"):
        try:
            st.session_state.eval_result = run_retrieval_evaluation()
        except Exception as exc:
            st.error(f"Evaluation failed: {type(exc).__name__}: {exc}")
    if "eval_result" in st.session_state:
        result = st.session_state.eval_result
        m1, m2, m3 = st.columns(3)
        m1.metric("Hit rate @ k", f"{result['hit_rate_at_k']:.0%}")
        m2.metric("Mean reciprocal rank", f"{result['mean_reciprocal_rank']:.3f}")
        m3.metric("Mean precision @ k", f"{result['mean_precision_at_k']:.3f}")
        st.write(f"{result['hits']} of {result['cases']} evaluation cases retrieved an expected section.")
        st.dataframe(result["outcomes"], use_container_width=True, hide_index=True)
        st.caption(result["metric_note"])

with tabs[3]:
    st.subheader("Operational observability")
    summary = observability_summary()
    m1, m2, m3 = st.columns(3)
    m1.metric("Research runs", summary["research_runs"])
    m2.metric("Trace events", summary["trace_events"])
    m3.metric("Failed runs", summary["failed_runs"])
    m4, m5, m6 = st.columns(3)
    m4.metric("Average latency", f"{summary['average_run_latency_ms']:.1f} ms")
    token_label = "Token estimates" if settings.llm_provider == "demo" else "Provider tokens"
    m5.metric(f"Input {token_label.lower()}", summary["input_tokens_observed"])
    m6.metric(f"Output {token_label.lower()}", summary["output_tokens_observed"])
    st.write("Estimated cost (USD):", summary["estimated_cost_usd"] if summary["estimated_cost_usd"] is not None else "Unknown — configure provider token rates")
    st.write("Langfuse export enabled:", summary["langfuse_enabled"])
    st.caption(summary["cost_note"])
    st.markdown("#### Recent trace events")
    st.dataframe(list_traces()[:100], use_container_width=True, hide_index=True)

with tabs[4]:
    st.subheader("Research run history")
    run_id = st.text_input("Enter a run ID to inspect")
    if run_id:
        result = get_run(run_id)
        if result:
            st.json(result)
            st.dataframe(list_traces(run_id), use_container_width=True, hide_index=True)
        else:
            st.warning("Run not found.")

st.divider()
st.caption("Research support only — not legal advice or a compliance determination. Verify every finding against authoritative source material.")
