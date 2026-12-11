"""Deterministic citation checks and golden-query retrieval evaluation."""
from __future__ import annotations
import json
import re
import uuid
from pathlib import Path
from app.config import ROOT
from app.database import EvaluationRow, SessionLocal, json_dump
from app.services.retrieval_service import retrieve

_CITATION_RE = re.compile(r"\[(S\d+|T\d+S\d+)\]")


def evaluate_answer(answer: str, evidence: list[dict]) -> dict:
    allowed = {item["source_id"] for item in evidence}
    found = set(_CITATION_RE.findall(answer or ""))
    valid = sorted(found & allowed)
    invalid = sorted(found - allowed)
    return {
        "answer_nonempty": bool((answer or "").strip()),
        "retrieval_count": len(evidence),
        "has_citations": bool(found),
        "valid_citation_count": len(valid),
        "invalid_citations": invalid,
        "citation_integrity": bool(found) and not invalid,
        "evidence_available": bool(evidence),
        "disclaimer_present": "not legal advice" in (answer or "").lower() or "not provide legal advice" in (answer or "").lower(),
        "limitations": ["Citation checks validate source IDs and presence only; they do not prove semantic support, faithfulness, or legal correctness."],
    }


def run_retrieval_evaluation(dataset_path: Path | None = None) -> dict:
    path = dataset_path or ROOT / "data" / "evaluation" / "retrieval_golden.json"
    cases = json.loads(path.read_text(encoding="utf-8"))
    outcomes = []
    hits = 0
    reciprocal_ranks = []
    precisions = []
    for case in cases:
        top_k = case.get("top_k", 5)
        results = retrieve(case["query"], top_k=top_k)
        expected_sections = [item.lower() for item in case.get("expected_sections", [])]
        expected_terms = [term.lower() for term in case.get("expected_terms", [])]
        relevance = []
        for item in results:
            section = item["section"].lower()
            content = item["content"].lower()
            if expected_sections:
                relevant = any(expected in section for expected in expected_sections)
            else:
                relevant = any(term in content for term in expected_terms)
            relevance.append(relevant)
        hit = any(relevance)
        hits += int(hit)
        first_rank = next((index for index, relevant in enumerate(relevance, start=1) if relevant), None)
        reciprocal_ranks.append(1 / first_rank if first_rank else 0.0)
        precisions.append(sum(relevance) / top_k if top_k else 0.0)
        matched_terms = [term for term in expected_terms if any(term in item["content"].lower() for item in results)]
        outcomes.append({
            "case_id": case["id"],
            "hit_at_k": hit,
            "reciprocal_rank": round(1 / first_rank, 4) if first_rank else 0.0,
            "precision_at_k": round(precisions[-1], 4),
            "matched_terms": matched_terms,
            "expected_sections": expected_sections,
            "retrieved_sections": [item["section"] for item in results],
            "retrieved": len(results),
        })
    count = len(cases)
    hit_rate = hits / count if count else 0.0
    mrr = sum(reciprocal_ranks) / count if count else 0.0
    mean_precision = sum(precisions) / count if count else 0.0
    result = {
        "dataset": path.name,
        "cases": count,
        "hits": hits,
        "hit_rate_at_k": round(hit_rate, 4),
        "mean_reciprocal_rank": round(mrr, 4),
        "mean_precision_at_k": round(mean_precision, 4),
        "outcomes": outcomes,
        "metric_note": "Metrics use manually specified expected sections/terms in a small golden set. They are a baseline, not a complete semantic relevance or answer faithfulness evaluation.",
    }
    with SessionLocal() as session:
        metrics = [
            ("retrieval_hit_rate_at_k", hit_rate),
            ("retrieval_mrr", mrr),
            ("retrieval_precision_at_k", mean_precision),
            ("retrieval_cases", count),
        ]
        for metric, value in metrics:
            session.add(EvaluationRow(evaluation_id=str(uuid.uuid4()), dataset_name=path.name, metric_name=metric, metric_value=float(value), details_json=json_dump(result)))
        session.commit()
    return result
