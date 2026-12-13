import pytest
from fastapi.testclient import TestClient

import app as app_module


@pytest.fixture(scope="module")
def client():
    return TestClient(app_module.app)


def test_health_and_index_page(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["chunks"] > 60
    page = client.get("/")
    assert page.status_code == 200 and "GROUND" in page.text and "/api/ask" in page.text


def test_ask_returns_full_trace_with_verifiable_citations(client):
    r = client.post("/api/ask", json={"question": "How many voting replicas can a HelixDB 3.x cluster have?"})
    assert r.status_code == 200
    t = r.json()
    assert set(t["stages"]) == {"bm25", "vector", "fused", "reranked", "final"}
    assert t["stages"]["reranked"][0]["features"].keys() == {"coverage", "phrase", "title", "fusion", "recency"}
    a = t["answer"]
    assert not a["refused"] and "7 voting replicas" in a["text"]
    for s in a["sentences"]:
        for c in s["citations"]:
            assert t["chunks"][c["chunk_id"]]["text"][c["start"]:c["end"]] == s["text"]


def test_ask_refusal_and_contradiction(client):
    refused = client.post("/api/ask", json={"question": "Who is the mayor of Port Avalon?"}).json()["answer"]
    assert refused["refused"] and refused["sentences"] == []
    conflict = client.post("/api/ask", json={"question": "How thick is Tethra's ice shell?"}).json()
    assert len(conflict["answer"]["contradictions"]) == 1
    for claim in conflict["answer"]["contradictions"][0]["claims"]:
        assert claim["chunk_id"] in conflict["chunks"]


def test_ask_modes_and_reranker_toggle(client):
    t = client.post("/api/ask", json={"question": "default port", "mode": "bm25", "rerank": False}).json()
    assert t["settings"]["mode"] == "bm25" and t["stages"]["reranked"] == []


@pytest.mark.parametrize("body", [{"question": ""}, {"question": "   "}, {"question": "x" * 501},
                                  {"question": "q", "mode": "dense"}, {}])
def test_ask_validation(client, body):
    assert client.post("/api/ask", json=body).status_code == 422


def test_llm_requested_but_not_configured(client, monkeypatch):
    for k in ("GROUNDTRUTH_LLM_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    r = client.post("/api/ask", json={"question": "default port", "use_llm": True})
    assert r.status_code == 400


def test_scorecard_and_ablation_endpoints_serve_recorded_results(client):
    sc = client.get("/api/scorecard").json()
    assert sc["metrics"]["all"]["n"] >= 100 and len(sc["records"]) == sc["metrics"]["all"]["n"]
    ab = client.get("/api/ablation").json()
    names = [r["name"] for r in ab["rows"]]
    assert names[:4] == ["BM25 only", "Vector (TF-IDF) only", "Hybrid (RRF)", "Hybrid + reranker (default)"]
    assert len(ab["stress_top1"]) == 4


def test_add_ask_and_delete_user_document(client, monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "USER_DOCS", tmp_path / "user_docs")
    r = client.post("/api/documents", json={"title": "Zephyr Cafe Menu",
                                            "text": "## Prices\nThe zephyr latte costs $4.20 at the Zephyr Cafe."})
    assert r.status_code == 201 and r.json()["doc_id"] == "user/zephyr-cafe-menu"
    assert client.post("/api/documents", json={"title": "Zephyr Cafe Menu", "text": "dup"}).status_code == 409
    docs = client.get("/api/corpus").json()["documents"]
    assert any(d["doc_id"] == "user/zephyr-cafe-menu" and d["user"] for d in docs)
    a = client.post("/api/ask", json={"question": "How much is a zephyr latte at the Zephyr Cafe?"}).json()["answer"]
    assert "$4.20" in a["text"]
    assert client.delete("/api/documents/zephyr-cafe-menu").status_code == 200
    assert client.delete("/api/documents/zephyr-cafe-menu").status_code == 404
    assert client.delete("/api/documents/..%2Fapp").status_code in (404, 422)
    assert not any(d["user"] for d in client.get("/api/corpus").json()["documents"])
