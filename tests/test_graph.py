"""Routing behaviour of the LangGraph workflow."""
from contractguard.graph import route_after_classify, route_after_risk
from contractguard.schemas import RiskFinding


def _finding(sev: str) -> RiskFinding:
    return RiskFinding(rule_id="r", title="t", severity=sev, clause_type="warranty")


def test_route_after_classify_unit():
    assert route_after_classify({"low_confidence": [0, 3]}) == "llm_refine"
    assert route_after_classify({"low_confidence": []}) == "risk_score"


def test_route_after_risk_unit():
    assert route_after_risk({"findings": [_finding("low"), _finding("medium")]}) == "redline"
    assert route_after_risk({"findings": [_finding("low")]}) == "missing_clauses"
    assert route_after_risk({"findings": []}) == "missing_clauses"


def test_low_confidence_contract_goes_through_refine(reviewer, contracts):
    report = reviewer.review(contracts["nda.txt"], "nda.txt")
    assert "llm_refine" in report.graph_path
    assert report.stats["refined_clauses"] >= 1
    assert set(report.node_timings_ms) == set(report.graph_path)


def test_confident_clean_contract_skips_refine_and_redline(reviewer):
    text = (
        "1. Governing Law. This Agreement shall be governed by and construed in accordance with the laws of "
        "the State of Delaware, without regard to its conflict of laws principles.\n"
        "2. Termination. Either party may terminate this Agreement upon thirty (30) days' written notice if the "
        "other party materially breaches this Agreement and fails to cure such breach within that period.\n"
    )
    report = reviewer.review(text)
    assert report.graph_path == ["segment", "classify", "risk_score", "missing_clauses", "report"]
    assert report.findings == []


def test_redlines_only_for_medium_and_high(reviewer, contracts):
    report = reviewer.review(contracts["saas_msa.txt"], "saas_msa.txt")
    assert "redline" in report.graph_path
    for f in report.findings:
        assert bool(f.suggested_redline) == (f.severity in ("high", "medium"))


def test_graph_mermaid_has_all_nodes(reviewer):
    src = reviewer.graph.get_graph().draw_mermaid()
    for node in ("segment", "classify", "llm_refine", "risk_score", "redline", "missing_clauses", "report"):
        assert node in src
