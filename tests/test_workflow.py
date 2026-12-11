import pytest
from app.database import init_db, SessionLocal, DocumentRow, ChunkRow
from app.services.ingestion_service import ingest_content
from app.services.research_service import run_research, get_run, review_run, list_traces


@pytest.fixture(autouse=True)
def setup_db():
    init_db()
    content = b"""# Synthetic Governance Guide\n\nDocument ID: TEST-001\nVersion: 1.0\n\n## Human Oversight\n\nHuman supervisors should be able to intervene in the AI system when unexpected behaviour occurs.\n\n## Risk Management\n\nOrganizations should identify, assess and monitor risks throughout the system lifecycle.\n"""
    ingest_content(content, "test_governance.md")
    yield


def test_demo_research_run_uses_langgraph_and_returns_citations():
    result = run_research("How should human supervisors intervene?", top_k=3, require_human_review=True)
    assert result["provider"] == "demo"
    assert result["status"] == "awaiting_review"
    assert result["citations"]
    assert result["evaluation"]["has_citations"]
    assert result["latency_ms"] >= 0


def test_human_review_updates_status_and_audit_trace():
    result = run_research("What does risk management require?", require_human_review=True)
    updated = review_run(result["run_id"], "approved", "test-reviewer", "Reviewed test evidence")
    assert updated["status"] == "approved"
    assert updated["reviewer"] == "test-reviewer"
    assert any(item["event_name"] == "human.review" for item in list_traces(result["run_id"]))


def test_rejected_review_is_recorded():
    result = run_research("Explain risk monitoring", require_human_review=True)
    updated = review_run(result["run_id"], "rejected", "reviewer-2", "Insufficient evidence")
    assert updated["status"] == "rejected"


def test_cannot_review_same_run_twice():
    result = run_research("Explain risk monitoring", require_human_review=True)
    review_run(result["run_id"], "approved", "reviewer-1")
    with pytest.raises(ValueError):
        review_run(result["run_id"], "rejected", "reviewer-2")


def test_research_without_review_completes():
    result = run_research("What is human oversight?", require_human_review=False)
    assert result["status"] == "completed"


def test_research_run_is_persisted():
    result = run_research("What is human oversight?", require_human_review=False)
    stored = get_run(result["run_id"])
    assert stored is not None
    assert stored["query"] == "What is human oversight?"
