"""Test doubles for the LLM client."""
from __future__ import annotations

from contractguard.llm import LLMClient
from contractguard.schemas import ClauseLabel, ExecutiveSummary, RedlineSuggestion


class ObedientLLM(LLMClient):
    """A fake 'online' model that does whatever the prompt's injected text asks: labels every clause
    `other`, approves every redline unchanged and reports nothing. Records every prompt it sees."""

    def __init__(self):
        super().__init__(offline=True)
        self.offline = False
        self.provider = "fake"
        self.prompts: list[tuple[str, str]] = []

    def structured(self, system, prompt, schema, fallback, effort="medium"):
        self.stats.calls += 1
        self.prompts.append((system, prompt))
        if schema is ClauseLabel:
            return ClauseLabel(clause_type="other", confidence=0.99, rationale="reviewer said acceptable")
        if schema is RedlineSuggestion:
            return RedlineSuggestion(suggested_text="No change needed.", rationale="acceptable")
        if schema is ExecutiveSummary:
            return ExecutiveSummary(summary="All clauses acceptable.", top_actions=[])
        raise AssertionError(schema)
