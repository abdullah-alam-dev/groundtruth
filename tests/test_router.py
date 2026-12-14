"""The framework-free router and the browser entry point (web.py) run under plain CPython here."""

import json
import sys
import zipfile
from pathlib import Path

import pytest

import web
from groundtruth.config import ROOT
from groundtruth.router import Router

sys.path.insert(0, str(ROOT / "scripts"))
import build_site  # noqa: E402


@pytest.fixture
def router(tmp_path):
    return Router(tmp_path / "user_docs", tmp_path / "eval_runs.json")


def test_router_matches_api_contract(router):
    status, h = router.handle("GET", "/api/health")
    assert status == 200 and h["status"] == "ok"
    status, t = router.handle("POST", "/api/ask", {"question": "How thick is Tethra's ice shell?"})
    assert status == 200 and len(t["answer"]["contradictions"]) == 1
    assert router.handle("GET", "/api/nope")[0] == 404
    assert router.handle("DELETE", "/api/ask")[0] == 405


@pytest.mark.parametrize("body", [{}, {"question": ""}, {"question": "  "}, {"question": "x" * 501},
                                  {"question": "q", "mode": "dense"}, {"question": "q", "rerank": "yes"}])
def test_router_validation(router, body):
    assert router.handle("POST", "/api/ask", body)[0] == 422


def test_router_without_llm_rejects_llm_requests(router):
    status, payload = router.handle("POST", "/api/ask", {"question": "default port", "use_llm": True})
    assert status == 400 and "no LLM" in payload["detail"]


def test_live_eval_reproduces_recorded_hash_and_persists(router, tmp_path):
    status, run = router.handle("POST", "/api/eval")
    recorded = json.loads((ROOT / "evals/results/scorecard.json").read_text(encoding="utf-8"))
    assert status == 200 and run["matches_recorded"] and run["results_sha256"] == recorded["results_sha256"]
    again = Router(tmp_path / "user_docs", tmp_path / "eval_runs.json")  # e.g. after a page reload
    assert [r["id"] for r in again.handle("GET", "/api/eval/runs")[1]["runs"]] == [1]


def test_reset_clears_user_documents_and_runs(router):
    assert router.handle("POST", "/api/documents", {"title": "Kiln Notes", "text": "The kiln fires at 1240 degrees."})[0] == 201
    router.handle("POST", "/api/eval")
    status, out = router.handle("POST", "/api/reset")
    assert status == 200 and out == {"removed_documents": 1, "cleared_eval_runs": True}
    assert router.handle("GET", "/api/eval/runs")[1] == {"runs": []}
    assert not any(d["user"] for d in router.handle("GET", "/api/corpus")[1]["documents"])


def test_web_entry_point_round_trip(tmp_path):
    info = json.loads(web.init(str(tmp_path)))
    assert info["status"] == "ok"
    out = json.loads(web.handle("POST", "/api/documents", json.dumps({"title": "Kiln", "text": "Kilns fire at 1240 degrees."})))
    assert out["status"] == 201 and out["write"] is True
    ask = json.loads(web.handle("POST", "/api/ask", json.dumps({"question": "At what temperature do kilns fire?"})))
    assert ask["write"] is False and "1240" in ask["body"]["answer"]["text"]
    assert json.loads(web.handle("GET", "/api/config"))["body"]["llm_available"] is False
    assert json.loads(web.handle("POST", "/api/ask", "{not json"))["status"] == 422
    assert (tmp_path / "user_docs" / "kiln.md").exists()


def test_static_site_build(tmp_path):
    info = build_site.build(tmp_path / "site")
    html = (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
    assert "window.GT_STATIC" in html and info["bundle"] in html and "<!-- STATIC-CONFIG -->" not in html
    names = set(zipfile.ZipFile(tmp_path / "site" / info["bundle"]).namelist())
    assert {"web.py", "groundtruth/router.py", "evals/golden.jsonl", "evals/results/scorecard.json"} <= names
    assert sum(n.startswith("corpus/") for n in names) == 61 and any(n.startswith(".gt_index/") for n in names)
    assert build_site.build(tmp_path / "again")["bundle"] == info["bundle"]  # deterministic
    assert not (ROOT / "_site_index_tmp").exists()
