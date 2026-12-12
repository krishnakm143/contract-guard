"""LLM refinement for low-confidence clause labels, with a lexicon-based fallback.

The classifier is confident on clauses that look like its training data. Where it is not
(definitions, preambles, unusual drafting) we escalate to the LLM with the top candidates
as context. Offline, a heading/keyword lexicon plays the same role, so the pipeline's
behaviour is deterministic and testable without an API key.
"""
from __future__ import annotations

import re

from .llm import LLMClient
from .safety import UNTRUSTED_NOTE, wrap_untrusted
from .schemas import ALL_LABELS, CLAUSE_TYPES, OTHER, ClauseLabel

# Heading cues are the strongest signal lawyers use; checked first.
HEADING_CUES: list[tuple[str, str]] = [
    (r"\bindemn", "indemnification"),
    (r"limitation of liability|\bliabilit", "limitation_of_liability"),
    (r"renewal|\brenew", "auto_renewal"),
    (r"terminat|\bterm\b", "termination"),
    (r"governing law|jurisdiction|venue|dispute", "governing_law"),
    (r"confidential|non-?disclosure", "confidentiality"),
    (r"intellectual property|invention|ownership|work product", "ip_assignment"),
    (r"non-?compet|restrictive covenant|non-?solicit", "non_compete"),
    (r"\bfees?\b|payment|compensation|salary|invoic", "payment_terms"),
    (r"data protection|privacy|personal data|security", "data_protection"),
    (r"warrant|disclaimer", "warranty"),
    (r"assignment|successors", "assignment"),
]
BOILERPLATE_HEADINGS = re.compile(
    r"agreement$|preamble|recital|definition|notice|entire|severab|counterpart|force majeure|miscellaneous|general|"
    r"remed|duties|position|benefit|expense|services|waiver|relationship",
    re.IGNORECASE,
)
BODY_CUES: dict[str, list[str]] = {
    "indemnification": ["indemnif", "hold harmless", "defend"],
    "limitation_of_liability": ["aggregate liability", "consequential damages", "liable for"],
    "termination": ["may terminate", "upon termination", "terminate this agreement"],
    "auto_renewal": ["automatically renew", "non-renewal", "renewal term", "evergreen"],
    "governing_law": ["governed by", "laws of", "jurisdiction of"],
    "confidentiality": ["confidential information", "in confidence", "disclose"],
    "ip_assignment": ["hereby assigns", "work made for hire", "inventions"],
    "non_compete": ["compete", "solicit", "competitor"],
    "payment_terms": ["invoice", "fees", "salary", "payable"],
    "data_protection": ["personal data", "data breach", "sub-processor", "data protection"],
    "warranty": ["warrants", "as is", "merchantability"],
    "assignment": ["may assign", "assign this agreement", "successors and assigns"],
}

SYSTEM = (
    "You are a senior commercial contracts attorney. Classify the contract clause into exactly one type. "
    f"Allowed types: {', '.join(ALL_LABELS)}. Use 'other' for boilerplate (definitions, notices, recitals, "
    "entire agreement, duties, benefits). Judge by the clause's legal operative effect, not by stray keywords. "
    + UNTRUSTED_NOTE
)


def heuristic_label(heading: str, text: str, candidates: list[tuple[str, float]]) -> ClauseLabel:
    """Deterministic fallback: heading lexicon -> boilerplate detection -> body cues -> model prior."""
    h = heading.strip()
    for pattern, label in HEADING_CUES:
        if re.search(pattern, h, re.IGNORECASE) and not re.search(r"agreement$", h, re.IGNORECASE):
            return ClauseLabel(clause_type=label, confidence=0.75, rationale=f"heading cue '{h}'")
    if BOILERPLATE_HEADINGS.search(h):
        return ClauseLabel(clause_type=OTHER, confidence=0.7, rationale=f"boilerplate heading '{h}'")
    lower = text.lower()
    scores = {t: sum(lower.count(cue) for cue in cues) for t, cues in BODY_CUES.items()}
    best, hits = max(scores.items(), key=lambda kv: kv[1])
    if hits >= 2:
        return ClauseLabel(clause_type=best, confidence=min(0.5 + 0.1 * hits, 0.8), rationale="body keyword cues")
    if candidates and candidates[0][1] >= 0.35:
        return ClauseLabel(clause_type=candidates[0][0], confidence=candidates[0][1], rationale="model prior")
    return ClauseLabel(clause_type=OTHER, confidence=0.4, rationale="no reliable signal; treated as boilerplate")


def refine_label(
    llm: LLMClient, heading: str, text: str, candidates: list[tuple[str, float]]
) -> tuple[ClauseLabel, str]:
    """Return (label, source) where source is 'llm' or 'heuristic'."""
    cand = ", ".join(f"{c} ({p:.2f})" for c, p in candidates)
    prompt = (
        f"Heading: {heading[:200]}\nClause text:\n{wrap_untrusted(text)}\n"
        f"Baseline classifier candidates: {cand}\nReturn the clause_type, a confidence 0-1 and a one-sentence rationale."
    )
    fallback_used = {"v": False}

    def fallback() -> ClauseLabel:
        fallback_used["v"] = True
        return heuristic_label(heading, text, candidates)

    label = llm.structured(SYSTEM, prompt, ClauseLabel, fallback=fallback, effort="low")
    if label.clause_type not in ALL_LABELS:  # defensive; Literal already constrains it
        label = heuristic_label(heading, text, candidates)
    return label, ("heuristic" if fallback_used["v"] else "llm")


__all__ = ["CLAUSE_TYPES", "heuristic_label", "refine_label"]
