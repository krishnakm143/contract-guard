"""Party-perspective switching: the same contract reviewed as customer vs provider."""
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from contractguard.api import app
from contractguard.cli import main
from contractguard.playbook import PartyResolver, Rule, load_playbook

client = TestClient(app)


def _rules(report):
    return {f.rule_id for f in report.findings}


def test_default_perspective_is_customer(reviewer, contracts):
    assert reviewer.review(contracts["saas_msa.txt"]).perspective == "customer"


def test_indemnity_is_adverse_only_to_the_indemnifying_side(reviewer):
    ours = "1. Indemnification. Customer shall indemnify and hold harmless Provider against any and all claims."
    theirs = "1. Indemnification. Provider shall indemnify and hold harmless Customer against any and all claims."
    assert "one_sided_indemnification" in _rules(reviewer.review(ours, perspective="customer"))
    assert "one_sided_indemnification" not in _rules(reviewer.review(ours, perspective="provider"))
    assert "one_sided_indemnification" not in _rules(reviewer.review(theirs, perspective="customer"))
    assert "one_sided_indemnification" in _rules(reviewer.review(theirs, perspective="provider"))


def test_termination_for_convenience_flips(reviewer):
    text = "1. Termination. Provider may terminate this Agreement for convenience upon sixty (60) days' notice."
    assert "termination_convenience_one_sided" in _rules(reviewer.review(text, perspective="customer"))
    assert "termination_convenience_one_sided" not in _rules(reviewer.review(text, perspective="provider"))


def test_mixed_actors_in_one_clause_still_fire(reviewer):
    text = ("1. Termination. Customer may terminate this Agreement for convenience. "
            "Provider may terminate this Agreement at any time without cause.")
    assert "termination_convenience_one_sided" in _rules(reviewer.review(text, perspective="customer"))
    assert "termination_convenience_one_sided" in _rules(reviewer.review(text, perspective="provider"))


def test_customer_only_and_provider_only_rules(reviewer):
    text = (
        "1. Fees and Payment. Customer shall pay each invoice within ninety (90) days of receipt.\n"
        "2. Warranty. Provider warrants that the Services will be error-free and uninterrupted.\n"
        "3. Renewal. This Agreement shall automatically renew unless notice of non-renewal is given ten (10) days "
        "before the end of the term.\n"
    )
    cust = _rules(reviewer.review(text, perspective="customer"))
    prov = _rules(reviewer.review(text, perspective="provider"))
    assert "auto_renewal_short_notice" in cust and "auto_renewal_short_notice" not in prov
    assert {"payment_terms_long", "warranty_overbroad"} <= prov
    assert not {"payment_terms_long", "warranty_overbroad"} & cust


def test_sample_msa_risk_drops_when_reviewed_as_provider(reviewer, contracts):
    cust = reviewer.review(contracts["saas_msa.txt"], perspective="customer")
    prov = reviewer.review(contracts["saas_msa.txt"], perspective="provider")
    assert prov.risk_score < cust.risk_score
    assert "warranty" not in {m.clause_type for m in prov.missing_clauses}  # customer-only requirement


def test_party_resolver():
    r = PartyResolver(load_playbook().party_aliases, "customer")
    assert r.actor_before("The Customer shall indemnify", 17) == "us"
    assert r.actor_before("Service Provider shall indemnify", 23) == "counterparty"
    assert r.actor_before("Each party shall indemnify", 16) == "mutual"
    assert r.actor_before("Provider pays. It shall indemnify", 23) is None  # previous sentence ignored
    with pytest.raises(ValueError):
        PartyResolver({}, "arbiter")


def test_playbook_rejects_actor_rule_without_match():
    with pytest.raises(ValidationError):
        Rule(id="x", clause_type="termination", severity="low", title="t", adverse_actor="us")
    with pytest.raises(ValidationError):
        Rule(id="x", clause_type="termination", severity="low", title="t", perspectives=["arbiter"])


def test_api_and_cli_accept_perspective(contracts, tmp_path, capsys):
    body = client.post("/review", json={"text": contracts["saas_msa.txt"], "perspective": "provider"}).json()
    assert body["perspective"] == "provider"
    path = tmp_path / "msa.txt"
    path.write_text(contracts["saas_msa.txt"])
    assert main(["review", str(path), "--as", "provider", "--no-color"]) == 0
    assert "Reviewed as   : provider" in capsys.readouterr().out
