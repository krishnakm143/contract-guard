from fastapi.testclient import TestClient

from contractguard.api import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert r.json()["llm_mode"] == "offline-heuristic"


def test_review_endpoint(contracts):
    r = client.post("/review", json={"text": contracts["nda.txt"], "document_name": "nda.txt"})
    assert r.status_code == 200
    body = r.json()
    assert body["contract_type"] == "nda"
    rule_ids = {f["rule_id"] for f in body["findings"]}
    assert {"uncapped_liability", "non_compete_long"} <= rule_ids
    assert body["node_timings_ms"] and body["graph_path"][0] == "segment"


def test_review_validation_errors():
    assert client.post("/review", json={"text": "too short"}).status_code == 422
    assert client.post("/review", json={}).status_code == 422


def test_review_html_endpoint(contracts):
    r = client.post("/review/html", json={"text": contracts["saas_msa.txt"]})
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]


def test_playbook_and_graph_endpoints():
    pb = client.get("/playbook").json()
    assert pb["name"] and any(rule["id"] == "uncapped_liability" for rule in pb["rules"])
    g = client.get("/graph")
    assert g.status_code == 200 and "llm_refine" in g.text and "graph TD" in g.text
