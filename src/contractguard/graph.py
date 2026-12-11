"""LangGraph orchestration of the review pipeline.

    segment -> classify -> (low-confidence?) -> llm_refine -> risk_score
                       \\-------- else ---------------------/
    risk_score -> (medium/high findings?) -> redline -> missing_clauses -> report
              \\----------------- else ------------------/

Each node is a thin wrapper over a :class:`~contractguard.pipeline.ContractReviewer`
stage, records its wall-clock time into ``timings_ms`` and its name into ``path``, so
every report carries a per-node latency breakdown and the exact route taken.
"""
from __future__ import annotations

import operator
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .schemas import Clause, MissingClause, ReviewReport, RiskFinding
from .segmenter import Segment, segment

if TYPE_CHECKING:
    from .pipeline import ContractReviewer


def _merge(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    return {**(a or {}), **(b or {})}


class ReviewState(TypedDict, total=False):
    text: str
    document_name: str
    perspective: str
    contract_type: str
    contract_type_confidence: float
    segments: list[Segment]
    clauses: list[Clause]
    low_confidence: list[int]
    findings: list[RiskFinding]
    missing: list[MissingClause]
    report: ReviewReport
    timings_ms: Annotated[dict[str, float], _merge]
    path: Annotated[list[str], operator.add]


# ---------------------------------------------------------------- routing functions
def route_after_classify(state: ReviewState) -> str:
    """Send the run through ``llm_refine`` only if some clause is below the confidence threshold."""
    return "llm_refine" if state.get("low_confidence") else "risk_score"


def route_after_risk(state: ReviewState) -> str:
    """Draft redlines only when there is at least one medium/high finding."""
    if any(f.severity in ("high", "medium") for f in state.get("findings", [])):
        return "redline"
    return "missing_clauses"


def _timed(name: str, fn: Callable[[ReviewState], dict[str, Any]]) -> Callable[[ReviewState], dict[str, Any]]:
    def node(state: ReviewState) -> dict[str, Any]:
        t0 = time.perf_counter()
        update = fn(state)
        update["timings_ms"] = {name: round((time.perf_counter() - t0) * 1000, 2)}
        update["path"] = [name]
        return update

    node.__name__ = name
    return node


def build_graph(reviewer: ContractReviewer):
    from .pipeline import detect_contract_type

    def segment_node(state: ReviewState) -> dict[str, Any]:
        ctype, conf = detect_contract_type(state["text"])
        return {"segments": segment(state["text"]), "contract_type": ctype, "contract_type_confidence": conf}

    def classify_node(state: ReviewState) -> dict[str, Any]:
        clauses = reviewer.classify_segments(state["segments"])
        return {"clauses": clauses, "low_confidence": reviewer.low_confidence(clauses)}

    def refine_node(state: ReviewState) -> dict[str, Any]:
        return {"clauses": reviewer.refine(state["clauses"], state["low_confidence"])}

    def risk_node(state: ReviewState) -> dict[str, Any]:
        return {"findings": reviewer.score_risks(state["clauses"], state.get("perspective"))}

    def redline_node(state: ReviewState) -> dict[str, Any]:
        findings = [f.model_copy() for f in state["findings"]]
        reviewer.suggest_redlines(findings, state["clauses"])
        return {"findings": findings}

    def missing_node(state: ReviewState) -> dict[str, Any]:
        return {"missing": reviewer.detect_missing(state["contract_type"], state["clauses"], state.get("perspective"))}

    def report_node(state: ReviewState) -> dict[str, Any]:
        findings = state.get("findings", [])
        if "redline" not in state.get("path", []):  # redline skipped: still strip low-risk redline text
            findings = [f.model_copy(update={"suggested_redline": ""}) for f in findings]
        report = reviewer.build_report(
            document_name=state.get("document_name", "contract"),
            contract_type=state["contract_type"],
            contract_type_confidence=state["contract_type_confidence"],
            clauses=state["clauses"],
            findings=findings,
            missing=state.get("missing", []),
            perspective=state.get("perspective"),
        )
        return {"report": report}

    g = StateGraph(ReviewState)
    for name, fn in (
        ("segment", segment_node),
        ("classify", classify_node),
        ("llm_refine", refine_node),
        ("risk_score", risk_node),
        ("redline", redline_node),
        ("missing_clauses", missing_node),
        ("report", report_node),
    ):
        g.add_node(name, _timed(name, fn))
    g.add_edge(START, "segment")
    g.add_edge("segment", "classify")
    g.add_conditional_edges(
        "classify", route_after_classify, {"llm_refine": "llm_refine", "risk_score": "risk_score"}
    )
    g.add_edge("llm_refine", "risk_score")
    g.add_conditional_edges(
        "risk_score", route_after_risk, {"redline": "redline", "missing_clauses": "missing_clauses"}
    )
    g.add_edge("redline", "missing_clauses")
    g.add_edge("missing_clauses", "report")
    g.add_edge("report", END)
    return g.compile()


def mermaid(reviewer: ContractReviewer | None = None) -> str:
    """Mermaid source of the compiled graph (what ``GET /graph`` returns)."""
    if reviewer is None:
        from .pipeline import ContractReviewer

        reviewer = ContractReviewer()
    return reviewer.graph.get_graph().draw_mermaid()
