"""Local trace persistence, cost estimation and optional Langfuse export."""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from app.config import settings
from app.database import SessionLocal, TraceRow, json_dump

logger = logging.getLogger("regulatory_assistant")


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> float | None:
    input_rate = settings.cost_input_usd_per_1m
    output_rate = settings.cost_output_usd_per_1m
    if input_rate is None or output_rate is None:
        return None
    return (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000


def record_trace(
    run_id: str,
    event_name: str,
    *,
    status: str = "success",
    latency_ms: float = 0.0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cost_usd: float | None = None,
    details: dict | None = None,
) -> None:
    trace = TraceRow(
        trace_id=str(uuid.uuid4()),
        run_id=run_id,
        event_name=event_name,
        status=status,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        estimated_cost_usd=cost_usd,
        details_json=json_dump(details or {}),
    )
    with SessionLocal() as session:
        session.add(trace)
        session.commit()
    logger.info("trace_event", extra={
        "run_id": run_id,
        "event_name": event_name,
        "status": status,
        "latency_ms": latency_ms,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost_usd": cost_usd,
    })


def export_langfuse_trace(run_id: str, name: str, input_data: dict, output_data: dict, events: list[dict] | None = None) -> bool:
    """Best-effort Langfuse v5 export. Local DB tracing remains authoritative."""
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return False
    try:
        from langfuse import get_client
        client = get_client()
        with client.start_as_current_observation(as_type="span", name=name) as span:
            span.update(
                input=input_data,
                output=output_data,
                metadata={"run_id": run_id, "application": "regulatory-research-assistant"},
            )
            for event in events or []:
                with client.start_as_current_observation(as_type="span", name=event.get("event_name", "workflow-event")) as child:
                    child.update(
                        output={key: value for key, value in event.items() if key != "event_name"},
                        metadata={"run_id": run_id},
                    )
        client.flush()
        return True
    except Exception:
        logger.exception("Langfuse export failed; local trace was retained")
        return False


def observability_summary() -> dict:
    from sqlalchemy import select, func
    from app.database import ResearchRunRow, TraceRow
    with SessionLocal() as session:
        run_count = session.scalar(select(func.count()).select_from(ResearchRunRow)) or 0
        trace_count = session.scalar(select(func.count()).select_from(TraceRow)) or 0
        avg_latency = session.scalar(select(func.avg(ResearchRunRow.latency_ms))) or 0.0
        failed = session.scalar(select(func.count()).select_from(ResearchRunRow).where(ResearchRunRow.status == "failed")) or 0
        total_input = session.scalar(select(func.sum(TraceRow.input_tokens))) or 0
        total_output = session.scalar(select(func.sum(TraceRow.output_tokens))) or 0
        costs = session.scalars(select(TraceRow.estimated_cost_usd)).all()
        known_costs = [x for x in costs if x is not None]
    return {
        "research_runs": run_count,
        "trace_events": trace_count,
        "failed_runs": failed,
        "average_run_latency_ms": round(float(avg_latency), 2),
        "input_tokens_observed": int(total_input),
        "output_tokens_observed": int(total_output),
        "estimated_cost_usd": round(sum(known_costs), 8) if known_costs else None,
        "cost_note": "Unknown unless per-million token rates are configured; demo-mode token counts are estimates.",
        "langfuse_enabled": bool(settings.langfuse_public_key and settings.langfuse_secret_key),
    }
