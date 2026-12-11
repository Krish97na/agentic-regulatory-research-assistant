"""FastAPI backend for ingestion, research, approvals, evaluation and operations."""
from __future__ import annotations
import hmac
import logging
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from app.config import ROOT, settings
from app.database import init_db
from app.schemas import ApprovalRequest, HealthResponse, ResearchRequest
from app.services.ingestion_service import ingest_content, ingest_directory, list_documents
from app.services.observability import observability_summary
from app.services.research_service import get_run, list_traces, review_run, run_research
from app.services.evaluation import run_retrieval_evaluation
from app.services.embedding_service import build_embedding_index
from app.agent.workflow import LANGGRAPH_AVAILABLE

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("regulatory_assistant.api")
@asynccontextmanager
async def lifespan(application: FastAPI):
    init_db()
    result = ingest_directory()
    logger.info("sample_ingestion", extra=result)
    yield


app = FastAPI(title="Regulatory Research Assistant API", version="1.0.0",
              description="Evidence-first regulatory research with LangGraph orchestration, evaluation and observability.",
              lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:8501"], allow_credentials=False,
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-API-Key"])



def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    if settings.app_api_key and not hmac.compare_digest(x_api_key or "", settings.app_api_key):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


@app.get("/api/health", response_model=HealthResponse)
def health() -> dict:
    return {"status": "ok", "provider": settings.llm_provider, "database": "configured",
            "workflow_engine": "langgraph" if LANGGRAPH_AVAILABLE else "local-test-fallback"}


@app.get("/api/documents")
def documents() -> list[dict]:
    return list_documents()


@app.post("/api/documents/ingest", dependencies=[Depends(require_api_key)])
async def ingest_uploads(files: list[UploadFile] = File(...)) -> dict:
    added = chunks = 0
    errors: list[str] = []
    for upload in files:
        try:
            data = await upload.read()
            _, chunk_count, was_added = ingest_content(data, upload.filename or "upload.md")
            if was_added:
                added += 1
                chunks += chunk_count
        except (OSError, ValueError) as exc:
            errors.append(f"{upload.filename}: {exc}")
    return {"documents_added": added, "chunks_added": chunks, "errors": errors}


@app.post("/api/research", dependencies=[Depends(require_api_key)])
def research(request: ResearchRequest) -> dict:
    try:
        return run_research(request.question, request.top_k, request.require_human_review, request.session_id)
    except Exception as exc:
        logger.exception("Research run failed")
        raise HTTPException(status_code=500, detail=f"Research run failed: {type(exc).__name__}") from exc


@app.get("/api/research/{run_id}")
def research_status(run_id: str) -> dict:
    result = get_run(run_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Research run not found")
    return result


@app.post("/api/research/{run_id}/review", dependencies=[Depends(require_api_key)])
def approve_research(run_id: str, request: ApprovalRequest) -> dict:
    try:
        return review_run(run_id, request.decision, request.reviewer, request.comment)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/evaluations/retrieval", dependencies=[Depends(require_api_key)])
def evaluate_retrieval() -> dict:
    try:
        return run_retrieval_evaluation()
    except Exception as exc:
        logger.exception("Retrieval evaluation failed")
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {type(exc).__name__}") from exc


@app.get("/api/observability/summary")
def observability() -> dict:
    return observability_summary()


@app.get("/api/traces")
def traces(run_id: str | None = None) -> list[dict]:
    return list_traces(run_id)


@app.post("/api/index/embeddings", dependencies=[Depends(require_api_key)])
def build_semantic_index() -> dict:
    try:
        return build_embedding_index()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Embedding index build failed")
        raise HTTPException(status_code=500, detail=f"Embedding index failed: {type(exc).__name__}") from exc
