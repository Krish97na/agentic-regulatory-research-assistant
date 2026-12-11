"""Pydantic API schemas."""
from __future__ import annotations

from datetime import datetime
from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    question: str = Field(min_length=5, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    require_human_review: bool = True
    session_id: str | None = None


class ApprovalRequest(BaseModel):
    decision: str = Field(pattern="^(approved|rejected)$")
    reviewer: str = Field(min_length=2, max_length=120)
    comment: str = Field(default="", max_length=2000)


class IngestResponse(BaseModel):
    documents_added: int
    chunks_added: int
    errors: list[str]


class ResearchResponse(BaseModel):
    run_id: str
    status: str
    answer: str
    citations: list[dict]
    evaluation: dict
    provider: str
    model: str
    usage: dict
    latency_ms: float
    estimated_cost_usd: float | None


class HealthResponse(BaseModel):
    status: str
    provider: str
    database: str
    workflow_engine: str
