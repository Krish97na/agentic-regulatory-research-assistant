from pathlib import Path
from app.config import ROOT
from app.services.ingestion_service import ingest_directory
from app.services.evaluation import run_retrieval_evaluation


def test_golden_retrieval_evaluation_returns_rank_metrics():
    ingest_directory(ROOT / "data" / "sample_docs")
    result = run_retrieval_evaluation()
    assert result["cases"] == 4
    assert 0.0 <= result["hit_rate_at_k"] <= 1.0
    assert 0.0 <= result["mean_reciprocal_rank"] <= 1.0
    assert 0.0 <= result["mean_precision_at_k"] <= 1.0
    assert len(result["outcomes"]) == 4
