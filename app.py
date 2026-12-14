"""GroundTruth dashboard: FastAPI backend serving one static page.

All API behaviour lives in the framework-free ``groundtruth.router.Router``, which the
browser build (web.py, running in Pyodide) uses too. This module only adds HTTP
validation, a write lock, and static file serving.

Run:  uvicorn app:app   ->  http://localhost:8000
"""

from __future__ import annotations

import threading

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from groundtruth import __version__
from groundtruth.config import ROOT
from groundtruth.llm import OpenAICompatibleGenerator
from groundtruth.router import MAX_QUESTION_CHARS, MAX_TITLE_CHARS, MAX_USER_DOC_CHARS, Router

STATIC = ROOT / "static"
USER_DOCS = ROOT / "user_docs"
RUNS_PATH = ROOT / ".gt_runtime" / "eval_runs.json"

app = FastAPI(title="GroundTruth", version=__version__, docs_url="/api/docs-ui", redoc_url=None)
_lock = threading.Lock()
_router = Router(USER_DOCS, RUNS_PATH, llm_factory=OpenAICompatibleGenerator.from_env)


def router() -> Router:
    # USER_DOCS is read at call time so it can be redirected (tests point it at a temp dir).
    _router.user_docs = USER_DOCS
    return _router


def _call(method: str, path: str, body: dict | None = None, write: bool = False):
    if write:
        with _lock:
            status, payload = router().handle(method, path, body)
    else:
        status, payload = router().handle(method, path, body)
    if status >= 400:
        raise HTTPException(status, payload["detail"])
    return payload


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    mode: str = Field(default="hybrid", pattern="^(bm25|vector|hybrid)$")
    rerank: bool = True
    use_llm: bool = False


class DocRequest(BaseModel):
    title: str = Field(min_length=1, max_length=MAX_TITLE_CHARS)
    text: str = Field(min_length=1, max_length=MAX_USER_DOC_CHARS)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return _call("GET", "/api/health")


@app.get("/api/config")
def config():
    return _call("GET", "/api/config")


@app.post("/api/ask")
def ask(req: AskRequest):
    return _call("POST", "/api/ask", req.model_dump())


@app.get("/api/scorecard")
def scorecard():
    return _call("GET", "/api/scorecard")


@app.get("/api/ablation")
def ablation():
    return _call("GET", "/api/ablation")


@app.get("/api/corpus")
def corpus():
    return _call("GET", "/api/corpus")


@app.post("/api/documents", status_code=201)
def add_document(req: DocRequest):
    """Add a user document (stored in user_docs/) and rebuild the index."""
    return _call("POST", "/api/documents", req.model_dump(), write=True)


@app.delete("/api/documents/{name}")
def delete_document(name: str):
    return _call("DELETE", f"/api/documents/{name}", write=True)


@app.post("/api/eval")
def run_eval():
    """Run the golden set now and compare the result hash with the recorded scorecard."""
    return _call("POST", "/api/eval", write=True)


@app.get("/api/eval/runs")
def eval_runs():
    return _call("GET", "/api/eval/runs")


@app.post("/api/reset")
def reset():
    """Delete user documents and eval-run history."""
    return _call("POST", "/api/reset", write=True)
