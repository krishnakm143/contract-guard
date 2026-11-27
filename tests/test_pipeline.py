import yaml
from conftest import DATA

from contractguard.pipeline import detect_contract_type
from contractguard.report import render_html, render_text


def test_contract_type_detection(contracts):
    assert detect_contract_type(contracts["nda.txt"])[0] == "nda"
    assert detect_contract_type(contracts["saas_msa.txt"])[0] == "saas_msa"
    assert detect_contract_type(contracts["employment_agreement.txt"])[0] == "employment"


def test_sample_contracts_match_gold_risks(reviewer, contracts):
    gold = yaml.safe_load((DATA / "annotations.yaml").read_text())["contracts"]
    for name, g in gold.items():
        report = reviewer.review(contracts[name], name)
        predicted = {f.rule_id for f in report.findings} | {f"missing:{m.clause_type}" for m in report.missing_clauses}
        expected = set(g["risks"]) | {f"missing:{m}" for m in g["missing"]}
        recall = len(predicted & expected) / len(expected)
        precision = len(predicted & expected) / max(len(predicted), 1)
        assert recall >= 0.8 and precision >= 0.8, (name, predicted ^ expected)


def test_missing_data_protection_in_msa(reviewer, contracts):
    report = reviewer.review(contracts["saas_msa.txt"])
    missing = {m.clause_type: m for m in report.missing_clauses}
    assert "data_protection" in missing and missing["data_protection"].severity == "high"
    assert "Personal Data" in missing["data_protection"].suggested_text


def test_reports_render(reviewer, contracts):
    report = reviewer.review(contracts["employment_agreement.txt"], "employment_agreement.txt")
    text = render_text(report, color=False)
    assert "Overall risk" in text and "ip_assignment_overbroad" in text and "\033[" not in text
    html = render_html(report)
    assert html.startswith("<!doctype html>") and "Overbroad IP assignment" in html


def test_html_escapes_contract_content(reviewer):
    report = reviewer.review(
        "1. Assignment. <script>alert(1)</script> Provider may assign this Agreement at any time without the "
        "consent of Customer."
    )
    assert "<script>alert(1)</script>" not in render_html(report)
