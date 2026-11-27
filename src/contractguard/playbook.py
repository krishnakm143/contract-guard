"""Playbook loading, validation and the deterministic rule engine."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .paths import DEFAULT_PLAYBOOK
from .schemas import ALL_LABELS, Severity

Unit = Literal["days", "months", "years", "hours", "percent"]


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


class Playbook(BaseModel):
    name: str
    description: str = ""
    perspective: str = ""
    severity_weights: dict[str, int] = Field(default_factory=lambda: {"high": 10, "medium": 5, "low": 2})
    low_confidence_threshold: float = Field(0.55, ge=0.0, le=1.0)
    rules: list[Rule]
    required_clauses: dict[str, dict[str, Requirement]] = Field(default_factory=dict)
    missing_clause_templates: dict[str, str] = Field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Playbook:
        with open(path, encoding="utf-8") as fh:
            return cls.model_validate(yaml.safe_load(fh))

    def rules_for(self, clause_type: str) -> list[Rule]:
        return [r for r in self.rules if r.clause_type == clause_type]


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


def evaluate_rule(rule: Rule, text: str) -> tuple[bool, str]:
    """Apply ``rule`` to ``text``. Returns (fired, evidence_sentence)."""
    evidence_pos: int | None = None
    if rule.match_any:
        found = None
        for pattern in rule.match_any:
            found = re.search(pattern, text, re.IGNORECASE)
            if found:
                break
        if not found:
            return False, ""
        evidence_pos = found.start()
    for pattern in rule.match_none:
        if re.search(pattern, text, re.IGNORECASE):
            return False, ""
    if rule.numbers:
        positions = [p for t in rule.numbers for p in _number_test_hits(t, text)]
        if not positions:
            return False, ""
        evidence_pos = positions[0] if evidence_pos is None else evidence_pos
    return True, sentence_at(text, evidence_pos)


def sentence_at(text: str, pos: int | None) -> str:
    """The sentence containing ``pos`` (or the first sentence) - used as redline evidence."""
    sentences = [(m.start(), m.group().strip()) for m in re.finditer(r"[^.!?]+(?:[.!?]+|$)", text)]
    if not sentences:
        return text.strip()
    if pos is None:
        return sentences[0][1]
    chosen = sentences[0][1]
    for start, sent in sentences:
        if start <= pos:
            chosen = sent
        else:
            break
    return chosen
