"""Playbook loading, validation and the deterministic rule engine."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .paths import DEFAULT_PLAYBOOK
from .schemas import ALL_LABELS, Severity

Unit = Literal["days", "months", "years", "hours", "percent"]
Perspective = Literal["customer", "provider"]
PERSPECTIVES: tuple[str, ...] = ("customer", "provider")


class NumberTest(BaseModel):
    unit: Unit
    op: Literal["lt", "le", "gt", "ge"]
    value: float
    near: str | None = None


class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    clause_type: str
    severity: Severity
    title: str
    rationale: str = ""
    redline: str = ""
    scope: Literal["clause", "contract"] = "clause"
    match_any: list[str] = Field(default_factory=list)
    match_none: list[str] = Field(default_factory=list)
    numbers: list[NumberTest] = Field(default_factory=list)
    # Which reviewing side the rule protects. A short opt-out window hurts the customer, not the
    # provider that benefits from it, so such rules only run for the side they protect.
    perspectives: list[Perspective] = Field(default_factory=lambda: list(PERSPECTIVES))
    # For asymmetric obligations: the rule fires only when the party performing the matched
    # `match_any` action is "us" (e.g. we alone indemnify) or the "counterparty" (e.g. they alone
    # may terminate for convenience). An actor that cannot be resolved is treated as adverse.
    adverse_actor: Literal["us", "counterparty"] | None = None

    @model_validator(mode="after")
    def _actor_needs_match(self) -> Rule:
        if self.adverse_actor and not self.match_any:
            raise ValueError(f"rule {self.id!r}: adverse_actor requires match_any")
        return self

    @field_validator("clause_type")
    @classmethod
    def _known_type(cls, v: str) -> str:
        if v not in ALL_LABELS:
            raise ValueError(f"unknown clause_type {v!r}")
        return v

    @field_validator("match_any", "match_none")
    @classmethod
    def _valid_regex(cls, v: list[str]) -> list[str]:
        for pattern in v:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
        return v


class Requirement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    severity: Severity
    rationale: str
    perspectives: list[Perspective] = Field(default_factory=lambda: list(PERSPECTIVES))


DEFAULT_PARTY_ALIASES: dict[str, list[str]] = {
    "customer": ["Customer", "Client", "Licensee", "Subscriber", "Buyer", "Purchaser", "Receiving Party",
                 "Recipient", "Employee"],
    "provider": ["Provider", "Service Provider", "Vendor", "Supplier", "Licensor", "Seller", "Disclosing Party",
                 "Company", "Employer"],
}


class Playbook(BaseModel):
    name: str
    description: str = ""
    perspective: str = ""
    # Defined terms that identify each side. "customer" is the receiving side of the deal
    # (customer / recipient / employee), "provider" the side that supplies it.
    party_aliases: dict[Perspective, list[str]] = Field(default_factory=lambda: dict(DEFAULT_PARTY_ALIASES))
    # Clause types that should appear once; two or more are flagged as potentially conflicting.
    single_instance_clauses: list[str] = Field(
        default_factory=lambda: ["governing_law", "limitation_of_liability", "auto_renewal"]
    )
    severity_weights: dict[str, int] = Field(default_factory=lambda: {"high": 10, "medium": 5, "low": 2})
    low_confidence_threshold: float = Field(0.55, ge=0.0, le=1.0)
    rules: list[Rule]
    required_clauses: dict[str, dict[str, Requirement]] = Field(default_factory=dict)
    missing_clause_templates: dict[str, str] = Field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Playbook:
        with open(path, encoding="utf-8") as fh:
            return cls.model_validate(yaml.safe_load(fh))

    def rules_for(self, clause_type: str, perspective: str | None = None) -> list[Rule]:
        return [
            r for r in self.rules
            if r.clause_type == clause_type and (perspective is None or perspective in r.perspectives)
        ]

    def party_resolver(self, perspective: str) -> PartyResolver:
        return PartyResolver(self.party_aliases, perspective)


_MUTUAL = re.compile(r"\b(?:each|either|neither|both)\s+part(?:y|ies)\b", re.IGNORECASE)


class PartyResolver:
    """Maps the party named before an action ("Customer shall indemnify") to us / counterparty."""

    def __init__(self, aliases: dict[str, list[str]], perspective: str):
        if perspective not in PERSPECTIVES:
            raise ValueError(f"unknown perspective {perspective!r}; expected one of {PERSPECTIVES}")
        self.perspective = perspective
        names = sorted(((n, side) for side, ns in aliases.items() for n in ns), key=lambda x: -len(x[0]))
        self._side = {n.lower(): side for n, side in names}
        alt = "|".join(re.escape(n) for n, _ in names) or r"(?!)"
        self._pattern = re.compile(rf"\b(?:{alt})\b", re.IGNORECASE)

    def actor_before(self, text: str, pos: int, window: int = 120) -> str | None:
        """'us', 'counterparty', 'mutual' or None for the nearest party named before ``pos`` in its sentence."""
        start = max(0, pos - window)
        for stop in ".;!?\n":
            cut = text.rfind(stop, start, pos)
            if cut != -1:
                start = max(start, cut + 1)
        chunk = text[start:pos]
        candidates = [(m.end(), "mutual") for m in _MUTUAL.finditer(chunk)]
        for m in self._pattern.finditer(chunk):
            side = self._side.get(m.group().lower())
            if side:
                candidates.append((m.end(), "us" if side == self.perspective else "counterparty"))
        return max(candidates)[1] if candidates else None


@lru_cache(maxsize=8)
def load_playbook(path: str | None = None) -> Playbook:
    return Playbook.from_yaml(path or DEFAULT_PLAYBOOK)


# ---------------------------------------------------------------- numeric extraction
_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fourteen": 14, "fifteen": 15,
    "eighteen": 18, "twenty": 20, "twenty-four": 24, "thirty": 30, "thirty-six": 36,
    "forty-five": 45, "forty-eight": 48, "sixty": 60, "seventy-two": 72, "ninety": 90,
}
_WORD_ALT = "|".join(sorted(map(re.escape, _WORDS), key=len, reverse=True))
_UNIT_RE = {
    "days": r"(?:business\s+|calendar\s+)?days?'?",
    "months": r"months?'?",
    "years": r"years?'?",
    "hours": r"hours?'?",
}
_NUM = rf"(?P<n>\d+(?:\.\d+)?|{_WORD_ALT})"


def extract_quantities(text: str, unit: str) -> list[tuple[float, int]]:
    """Return ``(value, char_offset)`` for each quantity of ``unit`` in ``text``.

    Handles "thirty (30) days", "30 days", "twelve-month", "2%", "two percent (2%)".
    """
    out: list[tuple[float, int]] = []
    if unit == "percent":
        for m in re.finditer(rf"{_NUM}\s*(?:%|percent\b)", text, re.IGNORECASE):
            out.append((_to_number(m.group("n")), m.start()))
        return out
    pattern = rf"\b{_NUM}(?:\s*\((?P<d>\d+(?:\.\d+)?)\))?[\s\-]*{_UNIT_RE[unit]}"
    for m in re.finditer(pattern, text, re.IGNORECASE):
        raw = m.group("d") or m.group("n")
        out.append((_to_number(raw), m.start()))
    return out


def _to_number(raw: str) -> float:
    raw = raw.lower()
    return float(_WORDS[raw]) if raw in _WORDS else float(raw)


_OPS = {
    "lt": lambda a, b: a < b,
    "le": lambda a, b: a <= b,
    "gt": lambda a, b: a > b,
    "ge": lambda a, b: a >= b,
}


def _number_test_hits(test: NumberTest, text: str) -> list[int]:
    hits = []
    for value, pos in extract_quantities(text, test.unit):
        if not _OPS[test.op](value, test.value):
            continue
        if test.near:
            window = text[max(0, pos - 80) : pos + 80]
            if not re.search(test.near, window, re.IGNORECASE):
                continue
        hits.append(pos)
    return hits


def _match_position(rule: Rule, text: str, parties: PartyResolver | None) -> int | None:
    """Position of the first ``match_any`` hit whose actor is adverse (or unknown), else None."""
    for pattern in rule.match_any:
        for found in re.finditer(pattern, text, re.IGNORECASE):
            if rule.adverse_actor is None or parties is None:
                return found.start()
            actor = parties.actor_before(text, found.start())
            if actor is None or actor == rule.adverse_actor:
                return found.start()
    return None


def evaluate_rule(rule: Rule, text: str, parties: PartyResolver | None = None) -> tuple[bool, str]:
    """Apply ``rule`` to ``text``. Returns (fired, evidence_sentence).

    ``parties`` enables actor checks for rules with ``adverse_actor``; without it those rules
    behave as before (any match counts).
    """
    evidence_pos: int | None = None
    if rule.match_any:
        evidence_pos = _match_position(rule, text, parties)
        if evidence_pos is None:
            return False, ""
    for pattern in rule.match_none:
        if re.search(pattern, text, re.IGNORECASE):
            return False, ""
    if rule.numbers:
        positions = [p for t in rule.numbers for p in _number_test_hits(t, text)]
        if not positions:
            return False, ""
        evidence_pos = positions[0] if evidence_pos is None else evidence_pos
    return True, sentence_at(text, evidence_pos)


MAX_EVIDENCE_CHARS = 600


def sentence_at(text: str, pos: int | None, max_chars: int = MAX_EVIDENCE_CHARS) -> str:
    """The sentence containing ``pos`` (or the first sentence) - used as redline evidence.

    Sentences longer than ``max_chars`` (run-on clauses with no full stop) are cut to a window
    around ``pos`` so evidence, reports and LLM prompts stay bounded.
    """
    sentences = [(m.start(), m.group().strip()) for m in re.finditer(r"[^.!?]+(?:[.!?]+|$)", text)]
    if not sentences:
        return text.strip()[:max_chars]
    chosen_start, chosen = sentences[0]
    if pos is not None:
        for start, sent in sentences:
            if start > pos:
                break
            chosen_start, chosen = start, sent
    if len(chosen) <= max_chars:
        return chosen
    offset = max(0, (pos or chosen_start) - chosen_start - max_chars // 3)
    offset = min(offset, len(chosen) - max_chars)
    prefix, suffix = ("..." if offset else ""), ("..." if offset + max_chars < len(chosen) else "")
    return prefix + chosen[offset : offset + max_chars].strip() + suffix
