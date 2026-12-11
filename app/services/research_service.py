"""Coordinates persistence, LangGraph execution, evaluation and trace export."""
from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from sqlalchemy import select
from app.database import ResearchRunRow, SessionLocal, TraceRow, json_dump, json_load
from app.agent.workflow import ResearchWorkflow
from app.services.observability import estimate_cost_usd, export_langfuse_trace, record_trace
from app.services.providers import get_provider


def run_research(question: str, top_k: int = 5, require_human_review: bool = True, session_id: str | None = None) -> dict:
    run_id = str(uuid.uuid4())
    provider = get_provider()
    started = time.perf_counter()
    with SessionLocal() as session:
        session.add(ResearchRunRow(
            run_id=run_id,
            query=question,
            status="running",
            provider=provider.name,
            model=provider.model,
            require_human_review=require_human_review,
        ))
        session.commit()

    try:
        workflow = ResearchWorkflow(provider)
        state = workflow.invoke({
            "run_id": run_id,
            "question": question,
            "top_k": top_k,
            "require_human_review": require_human_review,
        })
        latency_ms = (time.perf_counter() - started) * 1000
        cost = state.get("estimated_cost_usd")
        if cost is None and provider.name == "openai":
            cost = estimate_cost_usd(state.get("input_tokens", 0), state.get("output_tokens", 0))
        usage = {
            "input_tokens": state.get("input_tokens", 0),
            "output_tokens": state.get("output_tokens", 0),
            "measurement": "estimated_word_count" if provider.name == "demo" else "provider_reported",
            "tool_calls": len(state.get("tool_events", [])),
        }
        evidence = state.get("evidence", [])
        citations = [{
            "source_id": item["source_id"],
            "document_id": item["document_id"],
            "source_document_id": item.get("source_document_id", "not-specified"),
            "document_title": item["document_title"],
            "source_name": item["source_name"],
            "section": item["section"],
            "chunk_id": item["chunk_id"],
            "chunk_index": item["chunk_index"],
            "retrieval_score": item["retrieval_score"],
            "content": item["content"],
        } for item in evidence]
        final_status = state.get("status", "completed")
        with SessionLocal() as session:
            row = session.get(ResearchRunRow, run_id)
            row.status = final_status
            row.answer = state.get("answer", "")
            row.provider = state.get("provider", provider.name)
            row.model = state.get("model", provider.model)
            row.citations_json = json_dump(citations)
            row.evaluation_json = json_dump(state.get("evaluation", {}))
            row.usage_json = json_dump(usage)
            row.latency_ms = latency_ms
            row.estimated_cost_usd = cost
            session.commit()

        for event in state.get("stage_events", []):
            record_trace(run_id, event["event_name"], status=event.get("status", "success"),
                         latency_ms=event.get("latency_ms", 0), details=event)
        for event in state.get("tool_events", []):
            record_trace(run_id, f"tool.{event.get('tool_name', 'unknown')}",
                         status=event.get("status", "success"), details=event)
        record_trace(run_id, "llm.generation", status="success",
                     latency_ms=state.get("latency_ms", 0),
                     input_tokens=state.get("input_tokens", 0),
                     output_tokens=state.get("output_tokens", 0),
                     cost_usd=cost,
                     details={"provider": provider.name, "model": provider.model,
                              "usage_measurement": usage["measurement"]})
        langfuse_events = list(state.get("stage_events", [])) + [
            {"event_name": f"tool.{item.get('tool_name', 'unknown')}", **item}
            for item in state.get("tool_events", [])
        ]
        export_langfuse_trace(run_id, "regulatory-research-run",
                              {"question": question, "top_k": top_k},
                              {"status": final_status, "citation_count": len(citations), "evaluation": state.get("evaluation", {})},
                              events=langfuse_events)
        return {
            "run_id": run_id,
            "status": final_status,
            "answer": state.get("answer", ""),
            "citations": citations,
            "evaluation": state.get("evaluation", {}),
            "provider": state.get("provider", provider.name),
            "model": state.get("model", provider.model),
            "usage": usage,
            "latency_ms": round(latency_ms, 2),
            "estimated_cost_usd": cost,
        }
    except Exception as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        with SessionLocal() as session:
            row = session.get(ResearchRunRow, run_id)
            if row:
                row.status = "failed"
                row.answer = f"Research run failed: {type(exc).__name__}. Check server logs for details."
                row.latency_ms = latency_ms
                session.commit()
        record_trace(run_id, "research.run", status="failed", latency_ms=latency_ms,
                     details={"error_type": type(exc).__name__, "message": str(exc)[:500]})
        raise


def get_run(run_id: str) -> dict | None:
    with SessionLocal() as session:
        row = session.get(ResearchRunRow, run_id)
        if row is None:
            return None
        created_at = row.created_at
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        return {
            "run_id": row.run_id,
            "query": row.query,
            "status": row.status,
            "answer": row.answer,
            "provider": row.provider,
            "model": row.model,
            "citations": json_load(row.citations_json, []),
            "evaluation": json_load(row.evaluation_json, {}),
            "usage": json_load(row.usage_json, {}),
            "latency_ms": row.latency_ms,
            "estimated_cost_usd": row.estimated_cost_usd,
            "require_human_review": row.require_human_review,
            "approval_decision": row.approval_decision,
            "reviewer": row.reviewer,
            "review_comment": row.review_comment,
            "created_at": created_at.isoformat(),
        }


def review_run(run_id: str, decision: str, reviewer: str, comment: str = "") -> dict:
    if decision not in {"approved", "rejected"}:
        raise ValueError("decision must be approved or rejected")
    with SessionLocal() as session:
        row = session.get(ResearchRunRow, run_id)
        if row is None:
            raise LookupError("Research run not found")
        if row.status != "awaiting_review":
            raise ValueError(f"Run cannot be reviewed from status: {row.status}")
        row.status = decision
        row.approval_decision = decision
        row.reviewer = reviewer
        row.review_comment = comment
        session.commit()
    record_trace(run_id, "human.review", status=decision,
                 details={"reviewer": reviewer, "comment": comment})
    return get_run(run_id) or {}


def list_traces(run_id: str | None = None) -> list[dict]:
    with SessionLocal() as session:
        stmt = select(TraceRow).order_by(TraceRow.created_at.desc()).limit(200)
        if run_id:
            stmt = select(TraceRow).where(TraceRow.run_id == run_id).order_by(TraceRow.created_at.asc())
        rows = session.scalars(stmt).all()
        return [{"trace_id": x.trace_id, "run_id": x.run_id, "event_name": x.event_name,
                 "status": x.status, "latency_ms": x.latency_ms,
                 "input_tokens": x.input_tokens, "output_tokens": x.output_tokens,
                 "estimated_cost_usd": x.estimated_cost_usd,
                 "details": json_load(x.details_json, {}), "created_at": x.created_at.isoformat()} for x in rows]
