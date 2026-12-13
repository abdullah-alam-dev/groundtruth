"""GroundTruth dashboard: FastAPI backend serving one static page.

Run:  uvicorn app:app   ->  http://localhost:8000
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from groundtruth import __version__
from groundtruth.config import ROOT, default_settings
from groundtruth.evals import RESULTS_DIR
from groundtruth.llm import OpenAICompatibleGenerator
from groundtruth.pipeline import GroundTruth

STATIC = ROOT / "static"
USER_DOCS = ROOT / "user_docs"
MAX_USER_DOC_CHARS = 20_000

app = FastAPI(title="GroundTruth", version=__version__, docs_url="/api/docs-ui", redoc_url=None)
_lock = threading.Lock()


def _build_engine() -> GroundTruth:
    settings = default_settings()
    if USER_DOCS.exists() and any(USER_DOCS.iterdir()):
        settings = settings.replace(extra_docs=tuple(settings.extra_docs) + (str(USER_DOCS),))
    return GroundTruth(settings)


_engine = _build_engine()


def engine() -> GroundTruth:
    return _engine


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    mode: str = Field(default="hybrid", pattern="^(bm25|vector|hybrid)$")
    rerank: bool = True
    use_llm: bool = False


class DocRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=1, max_length=MAX_USER_DOC_CHARS)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    gt = engine()
    return {"status": "ok", "version": __version__, "chunks": len(gt.chunks), "fingerprint": gt.fingerprint}


@app.get("/api/config")
def config():
    gt = engine()
    return {"settings": {k: v for k, v in gt.settings.describe().items() if k != "extra_docs"},
            "llm_available": OpenAICompatibleGenerator.from_env() is not None,
            "documents": len({c.doc_id for c in gt.chunks}), "chunks": len(gt.chunks)}


@app.post("/api/ask")
def ask(req: AskRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(422, "question must not be blank")
    generator = None
    if req.use_llm:
        generator = OpenAICompatibleGenerator.from_env()
        if generator is None:
            raise HTTPException(400, "no LLM is configured on the server")
    gt = engine()
    settings = gt.settings.replace(mode=req.mode, rerank=req.rerank)
    try:
        return gt.trace(question, generator, settings)
    except OSError as exc:  # network failure talking to the optional LLM
        raise HTTPException(502, f"LLM request failed: {exc}") from exc


def _result(name: str):
    path = RESULTS_DIR / name
    if not path.exists():
        raise HTTPException(404, f"{name} not found; run the eval/ablation command with --save")
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@app.get("/api/scorecard")
def scorecard():
    return _result("scorecard.json")


@app.get("/api/ablation")
def ablation():
    return _result("ablation.json")


@app.get("/api/corpus")
def corpus():
    gt = engine()
    docs: dict[str, dict] = {}
    for c in gt.chunks:
        d = docs.setdefault(c.doc_id, {"doc_id": c.doc_id, "title": c.title, "date": c.date,
                                       "chunks": 0, "user": c.doc_id.startswith("user/")})
        d["chunks"] += 1
    return {"documents": list(docs.values())}


def _slug(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60]
    return slug or "document"


@app.post("/api/documents", status_code=201)
def add_document(req: DocRequest):
    """Add a user document (stored in user_docs/) and rebuild the index."""
    global _engine
    title = " ".join(req.title.split())
    body = req.text.replace("\r\n", "\n").strip()
    if not body:
        raise HTTPException(422, "text must not be blank")
    with _lock:
        USER_DOCS.mkdir(exist_ok=True)
        path = USER_DOCS / f"{_slug(title)}.md"
        if path.exists():
            raise HTTPException(409, f"a document named {path.stem!r} already exists")
        safe_title = title.replace("\n", " ").replace("---", "-")
        path.write_text(f"---\ntitle: {safe_title}\n---\n{body}\n", encoding="utf-8")
        try:
            _engine = _build_engine()
        except Exception as exc:
            path.unlink(missing_ok=True)
            _engine = _build_engine()
            raise HTTPException(422, f"document could not be indexed: {exc}") from exc
    return {"doc_id": f"user/{path.stem}", "chunks": sum(c.doc_id == f"user/{path.stem}" for c in _engine.chunks)}


@app.delete("/api/documents/{name}")
def delete_document(name: str):
    global _engine
    if not re.fullmatch(r"[a-z0-9-]{1,60}", name):
        raise HTTPException(422, "invalid document name")
    path = USER_DOCS / f"{name}.md"
    with _lock:
        if not path.exists():
            raise HTTPException(404, "no such user document")
        path.unlink()
        _engine = _build_engine()
    return {"deleted": f"user/{name}"}
