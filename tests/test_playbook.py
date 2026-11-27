import pytest
from pydantic import ValidationError

from contractguard.playbook import Playbook, Rule, evaluate_rule, extract_quantities, load_playbook


def test_number_extraction_handles_words_and_digits():
    text = "notice of non-renewal at least fifteen (15) days prior; interest of two percent (2%) per month; 3 years"
    assert [v for v, _ in extract_quantities(text, "days")] == [15]
    assert 2.0 in [v for v, _ in extract_quantities(text, "percent")]
    assert [v for v, _ in extract_quantities(text, "years")] == [3]


def test_auto_renewal_short_notice_rule():
    pb = load_playbook()
    rule = next(r for r in pb.rules if r.id == "auto_renewal_short_notice")
    fired, evidence = evaluate_rule(rule, "The term renews automatically unless notice is given ten (10) days before.")
    assert fired and "ten (10) days" in evidence
    assert not evaluate_rule(rule, "Renews unless notice of non-renewal is given sixty (60) days before.")[0]


def test_uncapped_vs_capped_liability():
    rule = next(r for r in load_playbook().rules if r.id == "uncapped_liability")
    assert evaluate_rule(rule, "Supplier's liability shall be unlimited.")[0]
    assert not evaluate_rule(rule, "Aggregate liability shall not exceed the fees paid in 12 months.")[0]


def test_playbook_rejects_unknown_clause_type_and_bad_regex():
    with pytest.raises(ValidationError):
        Rule(id="x", clause_type="not_a_type", severity="high", title="x")
    with pytest.raises(ValidationError):
        Rule(id="x", clause_type="warranty", severity="high", title="x", match_any=["(unclosed"])


def test_custom_playbook_from_yaml(tmp_path):
    p = tmp_path / "pb.yaml"
    p.write_text(
        "name: strict\nrules:\n  - id: any_gov_law\n    clause_type: governing_law\n    severity: high\n"
        "    title: Flag all governing law\n    match_any: ['laws? of']\n"
    )
    pb = Playbook.from_yaml(p)
    assert pb.name == "strict" and pb.rules[0].severity == "high"
