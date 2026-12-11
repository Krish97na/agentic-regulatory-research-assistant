"""LangGraph research workflow with explicit retrieval, generation and review stages."""
from __future__ import annotations

import time
from typing import TypedDict, Any
try:
    from langgraph.graph import END, START, StateGraph
    LANGGRAPH_AVAILABLE = True
except ImportError:  # Allows deterministic local tests before the optional stack is installed.
    LANGGRAPH_AVAILABLE = False
    START = "__start__"
    END = "__end__"

    class _FallbackCompiledGraph:
        def __init__(self, nodes, order):
            self.nodes = nodes
            self.order = order

        def invoke(self, state, config=None):
            current = dict(state)
            for name in self.order:
                current.update(self.nodes[name](current))
            return current

    class StateGraph:  # Minimal sequential fallback; installed projects use real LangGraph.
        def __init__(self, state_schema):
            self.nodes = {}
            self.edges = []

        def add_node(self, name, function):
            self.nodes[name] = function

        def add_edge(self, start, end):
            self.edges.append((start, end))

        def compile(self):
            order = [end for _start, end in self.edges if end != END]
            return _FallbackCompiledGraph(self.nodes, order)
from app.agent.tools import execute_tool, search_regulatory_documents
from app.services.evaluation import evaluate_answer
from app.services.providers import LLMProvider


class ResearchState(TypedDict, total=False):
    run_id: str
    question: str
    top_k: int
    require_human_review: bool
    query_plan: str
    evidence: list[dict]
    answer: str
    evaluation: dict
    status: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    estimated_cost_usd: float | None
    tool_events: list[dict]
    stage_events: list[dict]
    error: str


class ResearchWorkflow:
    """A bounded, observable LangGraph workflow; real providers may call read-only tools."""
    def __init__(self, provider: LLMProvider):
        self.provider = provider
        graph = StateGraph(ResearchState)
        graph.add_node("plan", self.plan)
        graph.add_node("retrieve", self.retrieve)
        graph.add_node("generate", self.generate)
        graph.add_node("evaluate", self.evaluate)
        graph.add_node("review_gate", self.review_gate)
        graph.add_edge(START, "plan")
        graph.add_edge("plan", "retrieve")
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", "evaluate")
        graph.add_edge("evaluate", "review_gate")
        graph.add_edge("review_gate", END)
        self.graph = graph.compile()

    @staticmethod
    def _event(name: str, started: float, **extra: Any) -> dict:
        return {"event_name": name, "latency_ms": round((time.perf_counter() - started) * 1000, 3), **extra}

    def plan(self, state: ResearchState) -> dict:
        started = time.perf_counter()
        question = state["question"].strip()
        return {
            "query_plan": "Search the indexed corpus, draft an evidence-constrained response, validate citations, then apply the review policy.",
            "stage_events": state.get("stage_events", []) + [self._event("agent.plan", started, status="success")],
            "tool_events": [],
        }

    def retrieve(self, state: ResearchState) -> dict:
        started = time.perf_counter()
        tool_result = search_regulatory_documents(state["question"], state.get("top_k", 5))
        evidence = tool_result["results"]
        event = {
            "tool_name": "search_regulatory_documents",
            "arguments": {"query": state["question"], "top_k": state.get("top_k", 5)},
            "result_count": len(evidence),
        }
        return {
            "evidence": evidence,
            "tool_events": [event],
            "stage_events": state.get("stage_events", []) + [self._event("agent.retrieve", started, status="success", result_count=len(evidence))],
        }

    def generate(self, state: ResearchState) -> dict:
        started = time.perf_counter()
        result = self.provider.generate(
            state["question"],
            state.get("evidence", []),
            tool_executor=execute_tool,
        )
        evidence = list(state.get("evidence", []))
        known_ids = {item["chunk_id"] for item in evidence}
        for item in getattr(result, "additional_evidence", []):
            if item.get("chunk_id") not in known_ids:
                item = dict(item)
                item["source_id"] = f"S{len(evidence) + 1}"
                evidence.append(item)
                known_ids.add(item.get("chunk_id"))
        tool_events = list(state.get("tool_events", [])) + list(getattr(result, "tool_calls", []))
        return {
            "answer": result.answer,
            "provider": result.provider,
            "model": result.model,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "latency_ms": result.latency_ms,
            "estimated_cost_usd": getattr(result, "estimated_cost_usd", None),
            "evidence": evidence,
            "tool_events": tool_events,
            "stage_events": state.get("stage_events", []) + [self._event("agent.generate", started, status="success", provider=result.provider, model=result.model)],
        }

    def evaluate(self, state: ResearchState) -> dict:
        started = time.perf_counter()
        evaluation = evaluate_answer(state.get("answer", ""), state.get("evidence", []))
        status = "awaiting_review" if state.get("require_human_review", True) else "completed"
        return {
            "evaluation": evaluation,
            "status": status,
            "stage_events": state.get("stage_events", []) + [self._event("agent.evaluate", started, status="success", citation_integrity=evaluation["citation_integrity"])],
        }

    def review_gate(self, state: ResearchState) -> dict:
        started = time.perf_counter()
        return {
            "stage_events": state.get("stage_events", []) + [self._event("agent.human_review_gate", started, status=state.get("status", "completed"), approval_required=state.get("require_human_review", True))]
        }

    def invoke(self, state: ResearchState) -> ResearchState:
        return self.graph.invoke(state, config={"recursion_limit": 12})
