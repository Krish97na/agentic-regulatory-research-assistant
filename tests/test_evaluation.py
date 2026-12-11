from app.services.evaluation import evaluate_answer


def test_citation_integrity_accepts_known_source_ids():
    evidence = [{"source_id": "S1"}, {"source_id": "S2"}]
    result = evaluate_answer("Human review is required [S1].", evidence)
    assert result["citation_integrity"] is True
    assert result["invalid_citations"] == []


def test_citation_integrity_flags_unknown_source_ids():
    evidence = [{"source_id": "S1"}]
    result = evaluate_answer("The clause says this [S9].", evidence)
    assert result["citation_integrity"] is False
    assert result["invalid_citations"] == ["S9"]


def test_empty_answer_does_not_pass():
    result = evaluate_answer("", [])
    assert result["answer_nonempty"] is False
    assert result["evidence_available"] is False
