from fastapi.testclient import TestClient
from app.api.main import app


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/api/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


def test_documents_endpoint_lists_seeded_sample():
    with TestClient(app) as client:
        response = client.get("/api/documents")
        assert response.status_code == 200
        assert isinstance(response.json(), list)


def test_research_and_review_api_flow():
    with TestClient(app) as client:
        response = client.post("/api/research", json={
            "question": "What does human oversight mean?",
            "top_k": 3,
            "require_human_review": True,
        })
        assert response.status_code == 200
        run = response.json()
        assert run["status"] == "awaiting_review"
        run_response = client.get(f"/api/research/{run['run_id']}")
        assert run_response.status_code == 200
        approval = client.post(f"/api/research/{run['run_id']}/review", json={
            "decision": "approved",
            "reviewer": "api-test-reviewer",
            "comment": "Reviewed in automated API test",
        })
        assert approval.status_code == 200
        assert approval.json()["status"] == "approved"


def test_semantic_index_requires_explicit_embedding_configuration():
    with TestClient(app) as client:
        response = client.post("/api/index/embeddings")
        assert response.status_code == 400
