"""Domain types shared by the pipeline, API and report renderers."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CLAUSE_TYPES: tuple[str, ...] = (
    "indemnification",
    "limitation_of_liability",
    "termination",
    "auto_renewal",
    "governing_law",
    "confidentiality",
    "ip_assignment",
    "non_compete",
    "payment_terms",
    "data_protection",
    "warranty",
    "assignment",
)
# Catch-all for boilerplate (definitions, notices, entire agreement, ...). Not one of the
# 12 reviewable types, but modelling it explicitly stops the classifier from forcing
# every "Notices" section into one of the substantive buckets.
OTHER = "other"
ALL_LABELS: tuple[str, ...] = (*CLAUSE_TYPES, OTHER)

ClauseTypeLiteral = Literal[
    "indemnification",
    "limitation_of_liability",
    "termination",
    "auto_renewal",
    "governing_law",
    "confidentiality",
    "ip_assignment",
    "non_compete",
    "payment_terms",
    "data_protection",
    "warranty",
    "assignment",
    "other",
]
Severity = Literal["high", "medium", "low"]
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}


# ---------- LLM structured-output schemas (strict) ----------
class ClauseLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    clause_type: ClauseTypeLiteral
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str


class RedlineSuggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    suggested_text: str
    rationale: str


class ExecutiveSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str
    top_actions: list[str]


# ---------- Pipeline output ----------
class Clause(BaseModel):
    index: int
    number: str | None = None
    heading: str
    text: str
    clause_type: str = OTHER
    confidence: float = 0.0
    label_source: Literal["model", "llm", "heuristic"] = "model"
    top_candidates: list[tuple[str, float]] = Field(default_factory=list)


class RiskFinding(BaseModel):
    rule_id: str
    title: str
    severity: Severity
    clause_type: str
    clause_index: int | None = None
    clause_heading: str | None = None
    evidence: str = ""
    rationale: str = ""
    suggested_redline: str = ""
    redline_source: Literal["playbook", "llm"] = "playbook"


class MissingClause(BaseModel):
    clause_type: str
    severity: Severity
    rationale: str
    suggested_text: str = ""


class ReviewReport(BaseModel):
    document_name: str = "contract"
    perspective: Literal["customer", "provider"] = "customer"
    contract_type: str
    contract_type_confidence: float
    risk_score: int = Field(ge=0, le=100)
    risk_grade: Literal["low", "moderate", "elevated", "high"]
    clauses: list[Clause]
    findings: list[RiskFinding]
    missing_clauses: list[MissingClause]
    summary: str
    top_actions: list[str]
    llm_mode: str
    playbook_name: str
    stats: dict[str, float | int | str] = Field(default_factory=dict)
    node_timings_ms: dict[str, float] = Field(default_factory=dict)
    graph_path: list[str] = Field(default_factory=list)

    def severity_counts(self) -> dict[str, int]:
        counts = {"high": 0, "medium": 0, "low": 0}
        for f in self.findings:
            counts[f.severity] += 1
        for m in self.missing_clauses:
            counts[m.severity] += 1
        return counts
