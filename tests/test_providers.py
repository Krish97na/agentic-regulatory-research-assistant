from app.services.providers import DemoProvider


def test_demo_provider_is_deterministic_and_explicit():
    provider = DemoProvider()
    evidence = [{"source_id": "S1", "section": "Human Oversight", "document_title": "Guide", "source_name": "guide.md", "content": "Supervisors can intervene."}]
    result = provider.generate("What is human oversight?", evidence)
    assert result.provider == "demo"
    assert "DEMO MODE" in result.answer
    assert "[S1]" in result.answer
    assert result.estimated_cost_usd is None
