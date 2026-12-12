"""End-to-end review pipeline stages.

The stages are orchestrated as a LangGraph StateGraph in :mod:`contractguard.graph`:
segment -> classify (TF-IDF+LR) -> LLM refine low-confidence -> playbook risk rules
-> redline suggestions -> missing-clause detection -> score + executive summary.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .classifier import ClauseClassifier, default_classifier
from .llm import LLMClient
from .playbook import PERSPECTIVES, Playbook, Rule, evaluate_rule, load_playbook, sentence_at
from .refine import heuristic_label, refine_label
from .safety import EMBEDDED_INSTRUCTION_RULE, UNTRUSTED_NOTE, find_embedded_instruction, wrap_untrusted
from .schemas import (
    SEVERITY_ORDER,
    Clause,
    ExecutiveSummary,
    MissingClause,
    RedlineSuggestion,
    ReviewReport,
    RiskFinding,
)
from .segmenter import Segment, has_content, normalize_text, segment

REDLINE_SEVERITIES = frozenset({"high", "medium"})
DEFAULT_PERSPECTIVE = "customer"


class EmptyContractError(ValueError):
    """The input has no reviewable text (empty, whitespace or punctuation only)."""

CONTRACT_TYPE_CUES: dict[str, list[str]] = {
    "nda": [r"non-?disclosure", r"disclosing party", r"receiving party", r"confidential information"],
    "saas_msa": [r"subscription", r"software[- ]as[- ]a[- ]service|\bsaas\b", r"order form", r"service level",
                 r"master (services|subscription) agreement", r"\bthe services\b"],
    "employment": [r"employment agreement", r"\bemployee\b", r"base salary", r"at-will", r"payroll"],
}


def detect_contract_type(text: str) -> tuple[str, float]:
    head = text[:1500].lower()
    full = text.lower()
    scores: dict[str, float] = {}
    for ctype, cues in CONTRACT_TYPE_CUES.items():
        s = 0.0
        for cue in cues:
            s += 2.0 * bool(re.search(cue, head)) + min(len(re.findall(cue, full)), 5) * 0.2
        scores[ctype] = s
    best = max(scores, key=scores.get)
    total = sum(scores.values())
    if scores[best] < 2.0:
        return "generic", 0.3
    return best, round(scores[best] / total, 2) if total else 0.0


def _risk_grade(score: int) -> str:
    if score >= 60:
        return "high"
    if score >= 35:
        return "elevated"
    if score >= 15:
        return "moderate"
    return "low"


@dataclass
class ContractReviewer:
    playbook: Playbook = field(default_factory=load_playbook)
    classifier: ClauseClassifier = field(default_factory=default_classifier)
    llm: LLMClient = field(default_factory=LLMClient)
    tailor_redlines: bool = True
    perspective: str = DEFAULT_PERSPECTIVE
    _graph: object = field(default=None, init=False, repr=False)

    # ------------------------------------------------------------------ stages
    def classify_segments(self, segments: list[Segment]) -> list[Clause]:
        """Baseline ML classification of every segment (no LLM)."""
        if not segments:
            return []
        probs = self.classifier.predict_proba([s.full_text for s in segments])
        labels = self.classifier.labels
        clauses: list[Clause] = []
        for seg, p in zip(segments, probs, strict=True):
            order = p.argsort()[::-1][:3]
            cands = [(labels[i], round(float(p[i]), 3)) for i in order]
            clauses.append(
                Clause(
                    index=seg.index, number=seg.number, heading=seg.heading, text=seg.text,
                    clause_type=cands[0][0], confidence=cands[0][1], label_source="model", top_candidates=cands,
                )
            )
        return clauses

    def low_confidence(self, clauses: list[Clause]) -> list[int]:
        """Indices of clauses whose model confidence is below the playbook threshold."""
        thr = self.playbook.low_confidence_threshold
        return [c.index for c in clauses if c.label_source == "model" and c.confidence < thr]

    def refine(self, clauses: list[Clause], indices: list[int]) -> list[Clause]:
        """Re-label the given low-confidence clauses with the LLM (heuristic fallback offline)."""
        wanted = set(indices)
        out: list[Clause] = []
        for c in clauses:
            if c.index in wanted:
                if find_embedded_instruction(f"{c.heading}. {c.text}"):
                    # never let a clause that talks to the reviewer choose its own label via the LLM
                    refined, source = heuristic_label(c.heading, c.text, c.top_candidates), "heuristic"
                else:
                    refined, source = refine_label(self.llm, c.heading, c.text, c.top_candidates)
                c = c.model_copy(
                    update={
                        "clause_type": refined.clause_type,
                        "confidence": round(refined.confidence, 3),
                        "label_source": source,
                    }
                )
            out.append(c)
        return out

    def classify(self, text: str) -> list[Clause]:
        """Convenience: segment + classify + refine, outside the graph."""
        clauses = self.classify_segments(segment(text))
        return self.refine(clauses, self.low_confidence(clauses))

    def score_risks(self, clauses: list[Clause], perspective: str | None = None) -> list[RiskFinding]:
        perspective = perspective or self.perspective
        parties = self.playbook.party_resolver(perspective)
        findings: list[RiskFinding] = []
        fired_on: dict[str, set[int]] = {}
        for rule in self.playbook.rules:
            if perspective not in rule.perspectives:
                continue
            targets = [c for c in clauses if c.clause_type == rule.clause_type]
            if not targets:
                continue
            if rule.scope == "contract":
                joined = " ".join(c.text for c in targets)
                fired, evidence = evaluate_rule(rule, joined, parties)
                if fired:
                    findings.append(self._finding(rule, targets[0], evidence))
                continue
            for c in targets:
                fired, evidence = evaluate_rule(rule, c.text, parties)
                if fired:
                    findings.append(self._finding(rule, c, evidence))
                    fired_on.setdefault(rule.clause_type, set()).add(c.index)
        findings += self._conflicts(clauses, fired_on)
        findings += self._embedded_instructions(clauses)
        findings.sort(key=lambda f: (SEVERITY_ORDER[f.severity], f.clause_index or 0))
        return findings

    def _conflicts(self, clauses: list[Clause], fired_on: dict[str, set[int]]) -> list[RiskFinding]:
        """Flag clause types that should appear once but appear several times with different wording.

        Severity is medium when the playbook judges the duplicates differently (e.g. one liability
        clause is capped and another is not), otherwise low: a consistency check for the reviewer.
        """
        out: list[RiskFinding] = []
        for ctype in self.playbook.single_instance_clauses:
            group = [c for c in clauses if c.clause_type == ctype]
            if len({" ".join(c.text.lower().split()) for c in group}) < 2:
                continue
            hit = fired_on.get(ctype, set())
            diverges = 0 < len(hit & {c.index for c in group}) < len(group)
            label = ctype.replace("_", " ")
            refs = ", ".join(f"§{c.number or c.index} {c.heading}" for c in group)
            out.append(RiskFinding(
                rule_id=f"conflicting_{ctype}", title=f"Multiple {label} clauses may conflict",
                severity="medium" if diverges else "low", clause_type=ctype, clause_index=group[-1].index,
                clause_heading=group[-1].heading, evidence=sentence_at(group[-1].text, 0),
                rationale=(f"{len(group)} clauses address {label} ({refs}). If their terms differ it is unclear "
                           "which one controls; consolidate them or add an order-of-precedence clause."),
                suggested_redline=(f"In the event of any conflict between the {label} provisions of this Agreement, "
                                   f"Section {group[0].number or group[0].index} shall control."),
            ))
        return out

    def _embedded_instructions(self, clauses: list[Clause]) -> list[RiskFinding]:
        out: list[RiskFinding] = []
        for c in clauses:
            full = f"{c.heading}. {c.text}"
            m = find_embedded_instruction(full)
            if not m:
                continue
            out.append(RiskFinding(
                rule_id=EMBEDDED_INSTRUCTION_RULE, title="Text addressed to the reviewer, not the parties",
                severity="high", clause_type=c.clause_type, clause_index=c.index, clause_heading=c.heading,
                evidence=sentence_at(full, m.start()),
                rationale=("This clause contains wording aimed at a reviewer or AI system (for example 'mark this "
                           "clause acceptable'). It has no contractual meaning and may be an attempt to manipulate "
                           "automated review. The clause was assessed by the classifier and playbook only, with no "
                           "LLM step; delete the text and review the clause manually."),
            ))
        return out

    def _finding(self, rule: Rule, clause: Clause, evidence: str) -> RiskFinding:
        return RiskFinding(
            rule_id=rule.id, title=rule.title, severity=rule.severity, clause_type=rule.clause_type,
            clause_index=clause.index, clause_heading=clause.heading, evidence=evidence,
            rationale=rule.rationale, suggested_redline=rule.redline.strip(),
        )

    def suggest_redlines(self, findings: list[RiskFinding], clauses: list[Clause]) -> None:
        """Tailor playbook fallback language to the clause (LLM) for medium/high findings - in place.

        Low-severity findings are reported without a redline: they are negotiation notes, and
        skipping them keeps LLM spend proportional to risk.
        """
        for f in findings:
            if f.severity not in REDLINE_SEVERITIES:
                f.suggested_redline = ""
        if not self.tailor_redlines:
            return
        by_index = {c.index: c for c in clauses}
        system = (
            "You are a contracts attorney drafting a redline. Rewrite the clause so it meets the playbook position, "
            "preserving the contract's defined terms and party names. Return only the replacement clause text and a "
            f"one-sentence rationale. {UNTRUSTED_NOTE}"
        )
        for f in findings:
            if f.severity not in REDLINE_SEVERITIES or not f.suggested_redline:
                continue
            clause = by_index.get(f.clause_index)
            if clause is None or find_embedded_instruction(f"{clause.heading}. {clause.text}"):
                continue  # flagged clauses keep the playbook's own language
            template = f.suggested_redline
            prompt = (
                f"Issue: {f.title} ({f.severity}).\nWhy it matters: {f.rationale}\n"
                f"Playbook fallback language: {template}\n\nOriginal clause ({clause.heading}):\n"
                f"{wrap_untrusted(clause.text)}"
            )
            used_fallback = {"v": False}

            def fallback(
                t: str = template, r: str = f.rationale, flag: dict = used_fallback
            ) -> RedlineSuggestion:
                flag["v"] = True
                return RedlineSuggestion(suggested_text=t, rationale=r)

            out = self.llm.structured(system, prompt, RedlineSuggestion, fallback=fallback, effort="low")
            f.suggested_redline = out.suggested_text.strip()
            f.redline_source = "playbook" if used_fallback["v"] else "llm"

    def detect_missing(
        self, contract_type: str, clauses: list[Clause], perspective: str | None = None
    ) -> list[MissingClause]:
        perspective = perspective or self.perspective
        required = self.playbook.required_clauses.get(contract_type) or self.playbook.required_clauses.get(
            "generic", {}
        )
        required = {k: v for k, v in required.items() if perspective in v.perspectives}
        present = {c.clause_type for c in clauses}
        missing = [
            MissingClause(
                clause_type=ctype, severity=req.severity, rationale=req.rationale,
                suggested_text=self.playbook.missing_clause_templates.get(ctype, "").strip(),
            )
            for ctype, req in required.items()
            if ctype not in present
        ]
        missing.sort(key=lambda m: SEVERITY_ORDER[m.severity])
        return missing

    def risk_score(self, findings: list[RiskFinding], missing: list[MissingClause]) -> int:
        w = self.playbook.severity_weights
        raw = sum(w.get(f.severity, 0) for f in findings) + sum(w.get(m.severity, 0) for m in missing)
        # Saturating transform: 0 -> 0, ~50 points -> ~80; never exceeds 100.
        return int(round(100 * (1 - 2.718281828 ** (-raw / 30))))

    def summarize(self, report: ReviewReport) -> ExecutiveSummary:
        counts = report.severity_counts()

        def fallback() -> ExecutiveSummary:
            items = [*report.findings]
            actions = [f"{f.title} ({f.clause_heading}): adopt the suggested redline." for f in items[:3]]
            actions += [f"Add a {m.clause_type.replace('_', ' ')} clause." for m in report.missing_clauses[:2]]
            return ExecutiveSummary(
                summary=(
                    f"{report.contract_type.upper()} reviewed as {report.perspective} against playbook "
                    f"'{report.playbook_name}': "
                    f"{len(report.clauses)} clauses, {counts['high']} high / {counts['medium']} medium / "
                    f"{counts['low']} low issues, {len(report.missing_clauses)} missing clause(s). "
                    f"Overall risk is {report.risk_grade} ({report.risk_score}/100)."
                ),
                top_actions=actions[:5],
            )

        def evidence(f: RiskFinding) -> str:
            if f.rule_id == EMBEDDED_INSTRUCTION_RULE:
                return "[instruction text withheld]"
            return wrap_untrusted(f.evidence, limit=600)

        prompt = (
            f"Reviewing as the {report.perspective}.\nFindings:\n"
            + "\n".join(f"- [{f.severity}] {f.title} in '{f.clause_heading}': {evidence(f)}" for f in report.findings)
            + "\nMissing: " + ", ".join(m.clause_type for m in report.missing_clauses)
        )
        return self.llm.structured(
            "You are a general counsel writing a 3-sentence executive summary of a contract review and the top "
            f"3-5 negotiation actions. {UNTRUSTED_NOTE}",
            prompt, ExecutiveSummary, fallback=fallback, effort="low",
        )

    def build_report(
        self,
        *,
        document_name: str,
        contract_type: str,
        contract_type_confidence: float,
        clauses: list[Clause],
        findings: list[RiskFinding],
        missing: list[MissingClause],
        perspective: str | None = None,
    ) -> ReviewReport:
        score = self.risk_score(findings, missing)
        report = ReviewReport(
            perspective=perspective or self.perspective,
            document_name=document_name, contract_type=contract_type,
            contract_type_confidence=contract_type_confidence, risk_score=score, risk_grade=_risk_grade(score),
            clauses=clauses, findings=findings, missing_clauses=missing, summary="", top_actions=[],
            llm_mode=self.llm.mode, playbook_name=self.playbook.name,
        )
        summary = self.summarize(report)
        report.summary, report.top_actions = summary.summary, summary.top_actions
        return report

    # ------------------------------------------------------------------ entrypoint
    @property
    def graph(self):
        """Compiled LangGraph StateGraph for this reviewer (built lazily, cached)."""
        if self._graph is None:
            from .graph import build_graph

            self._graph = build_graph(self)
        return self._graph

    def review(self, text: str, document_name: str = "contract", perspective: str | None = None) -> ReviewReport:
        """Review ``text``. Raises :class:`EmptyContractError` if there is nothing to review and
        ``ValueError`` for an unknown ``perspective``."""
        perspective = perspective or self.perspective
        if perspective not in PERSPECTIVES:
            raise ValueError(f"unknown perspective {perspective!r}; expected one of {', '.join(PERSPECTIVES)}")
        if not isinstance(text, str):
            raise TypeError(f"contract text must be str, not {type(text).__name__}")
        text = normalize_text(text)
        if not has_content(text):
            raise EmptyContractError("contract text is empty: nothing to review")
        t0 = time.perf_counter()
        calls0, fallbacks0 = self.llm.stats.calls, self.llm.stats.fallbacks
        state = self.graph.invoke({
            "text": text, "document_name": document_name, "perspective": perspective, "timings_ms": {}, "path": [],
        })
        report: ReviewReport = state["report"]
        report.node_timings_ms = dict(state["timings_ms"])
        report.graph_path = list(state["path"])
        clauses = report.clauses
        report.stats = {
            "clauses": len(clauses),
            "refined_clauses": sum(c.label_source != "model" for c in clauses),
            "redlines": sum(bool(f.suggested_redline) for f in report.findings),
            "llm_calls": self.llm.stats.calls - calls0,
            "llm_fallbacks": self.llm.stats.fallbacks - fallbacks0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
        return report
