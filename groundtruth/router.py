"""Framework-free API router shared by the FastAPI server (app.py) and the browser build (web.py).

``Router.handle(method, path, body)`` returns ``(status, payload)``. It needs no
threads, sockets or web framework, so the same code runs under CPython and Pyodide.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Callable

from . import __version__
from .config import default_settings
from .evals import RESULTS_DIR, load_golden, run_eval
from .pipeline import GroundTruth

MAX_QUESTION_CHARS = 500
MAX_TITLE_CHARS = 120
MAX_USER_DOC_CHARS = 20_000
MAX_EVAL_RUNS = 20
MODES = ("bm25", "vector", "hybrid")


class HTTPError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def _slug(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60]
    return slug or "document"


class Router:
    """All API behaviour. Mutable state: user documents and the eval-run history file."""

    def __init__(self, user_docs: Path, runs_path: Path, llm_factory: Callable[[], object | None] | None = None,
                 results_dir: Path = RESULTS_DIR):
        self.user_docs = Path(user_docs)
        self.runs_path = Path(runs_path)
        self.results_dir = Path(results_dir)
        self.llm_factory = llm_factory or (lambda: None)
        self.engine = self._build_engine()

    # ---- engine -----------------------------------------------------------------
    def _build_engine(self) -> GroundTruth:
        settings = default_settings()
        if self.user_docs.exists() and any(self.user_docs.iterdir()):
            settings = settings.replace(extra_docs=tuple(settings.extra_docs) + (str(self.user_docs),))
        return GroundTruth(settings)

    def rebuild(self) -> None:
        self.engine = self._build_engine()

    # ---- dispatch ---------------------------------------------------------------
    def handle(self, method: str, path: str, body: dict | None = None) -> tuple[int, object]:
        method = method.upper()
        path = path.split("?", 1)[0]
        routes = {
            ("GET", "/api/health"): self.health,
            ("GET", "/api/config"): self.config,
            ("POST", "/api/ask"): self.ask,
            ("GET", "/api/scorecard"): lambda: self._result("scorecard.json"),
            ("GET", "/api/ablation"): lambda: self._result("ablation.json"),
            ("GET", "/api/corpus"): self.corpus,
            ("POST", "/api/documents"): self.add_document,
            ("POST", "/api/eval"): self.run_eval,
            ("GET", "/api/eval/runs"): self.eval_runs,
            ("POST", "/api/reset"): self.reset,
        }
        try:
            if (method, path) in routes:
                fn = routes[(method, path)]
                return (201 if path == "/api/documents" else 200), (fn(body or {}) if method == "POST" else fn())
            m = re.fullmatch(r"/api/documents/(.+)", path)
            if m and method == "DELETE":
                return 200, self.delete_document(m.group(1))
            if any(p == path for _, p in routes):
                raise HTTPError(405, "method not allowed")
            raise HTTPError(404, "not found")
        except HTTPError as exc:
            return exc.status, {"detail": exc.detail}

    # ---- handlers -----------------------------------------------------------------
    def health(self) -> dict:
        gt = self.engine
        return {"status": "ok", "version": __version__, "chunks": len(gt.chunks), "fingerprint": gt.fingerprint}

    def config(self) -> dict:
        gt = self.engine
        return {"settings": {k: v for k, v in gt.settings.describe().items() if k != "extra_docs"},
                "llm_available": self.llm_factory() is not None,
                "documents": len({c.doc_id for c in gt.chunks}), "chunks": len(gt.chunks)}

    def ask(self, body: dict) -> dict:
        question = body.get("question")
        if not isinstance(question, str) or not question.strip():
            raise HTTPError(422, "question must be a non-blank string")
        if len(question) > MAX_QUESTION_CHARS:
            raise HTTPError(422, f"question must be at most {MAX_QUESTION_CHARS} characters")
        mode = body.get("mode", "hybrid")
        if mode not in MODES:
            raise HTTPError(422, "mode must be one of bm25, vector, hybrid")
        rerank = body.get("rerank", True)
        if not isinstance(rerank, bool):
            raise HTTPError(422, "rerank must be a boolean")
        generator = None
        if body.get("use_llm"):
            generator = self.llm_factory()
            if generator is None:
                raise HTTPError(400, "no LLM is configured on the server")
        gt = self.engine
        settings = gt.settings.replace(mode=mode, rerank=rerank)
        try:
            return gt.trace(question.strip(), generator, settings)
        except OSError as exc:  # network failure talking to the optional LLM
            raise HTTPError(502, f"LLM request failed: {exc}") from exc

    def _result(self, name: str) -> object:
        path = self.results_dir / name
        if not path.exists():
            raise HTTPError(404, f"{name} not found; run the eval/ablation command with --save")
        return json.loads(path.read_text(encoding="utf-8"))

    def corpus(self) -> dict:
        docs: dict[str, dict] = {}
        for c in self.engine.chunks:
            d = docs.setdefault(c.doc_id, {"doc_id": c.doc_id, "title": c.title, "date": c.date,
                                           "chunks": 0, "user": c.doc_id.startswith("user/")})
            d["chunks"] += 1
        return {"documents": list(docs.values())}

    def add_document(self, body: dict) -> dict:
        title, text = body.get("title"), body.get("text")
        if not isinstance(title, str) or not 1 <= len(title) <= MAX_TITLE_CHARS or not title.strip():
            raise HTTPError(422, f"title must be 1-{MAX_TITLE_CHARS} characters")
        if not isinstance(text, str) or not 1 <= len(text) <= MAX_USER_DOC_CHARS:
            raise HTTPError(422, f"text must be 1-{MAX_USER_DOC_CHARS} characters")
        title = " ".join(title.split())
        body_text = text.replace("\r\n", "\n").strip()
        if not body_text:
            raise HTTPError(422, "text must not be blank")
        self.user_docs.mkdir(parents=True, exist_ok=True)
        path = self.user_docs / f"{_slug(title)}.md"
        if path.exists():
            raise HTTPError(409, f"a document named {path.stem!r} already exists")
        safe_title = title.replace("---", "-")
        path.write_text(f"---\ntitle: {safe_title}\n---\n{body_text}\n", encoding="utf-8")
        try:
            self.rebuild()
        except Exception as exc:
            path.unlink(missing_ok=True)
            self.rebuild()
            raise HTTPError(422, f"document could not be indexed: {exc}") from exc
        doc_id = f"user/{path.stem}"
        return {"doc_id": doc_id, "chunks": sum(c.doc_id == doc_id for c in self.engine.chunks)}

    def delete_document(self, name: str) -> dict:
        if not re.fullmatch(r"[a-z0-9-]{1,60}", name):
            raise HTTPError(422, "invalid document name")
        path = self.user_docs / f"{name}.md"
        if not path.exists():
            raise HTTPError(404, "no such user document")
        path.unlink()
        self.rebuild()
        return {"deleted": f"user/{name}"}

    # ---- live evaluation --------------------------------------------------------
    def _load_runs(self) -> list[dict]:
        if not self.runs_path.exists():
            return []
        try:
            runs = json.loads(self.runs_path.read_text(encoding="utf-8"))
            return runs if isinstance(runs, list) else []
        except (ValueError, OSError):
            return []

    def run_eval(self, body: dict | None = None) -> dict:
        """Run the golden set now (built-in corpus only) and compare with the recorded scorecard."""
        t0 = time.perf_counter()
        result = run_eval(GroundTruth(default_settings().replace(extra_docs=())), load_golden())
        seconds = time.perf_counter() - t0
        try:
            recorded = self._result("scorecard.json")["results_sha256"]
        except HTTPError:
            recorded = None
        m = result["metrics"]["all"]
        run = {
            "id": len(self._load_runs()) + 1,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seconds": round(seconds, 2),
            "results_sha256": result["results_sha256"],
            "recorded_sha256": recorded,
            "matches_recorded": result["results_sha256"] == recorded,
            "questions": m["n"],
            "correct": sum(1 for r in result["records"] if r["correct"]),
            "metrics": {k: m[k] for k in ("answer_correctness", "answered_accuracy", "recall_at_1",
                                          "citation_precision", "faithfulness", "refusal_accuracy",
                                          "contradiction_detection")},
        }
        runs = (self._load_runs() + [run])[-MAX_EVAL_RUNS:]
        self.runs_path.parent.mkdir(parents=True, exist_ok=True)
        self.runs_path.write_text(json.dumps(runs, indent=1), encoding="utf-8")
        return run

    def eval_runs(self) -> dict:
        return {"runs": self._load_runs()}

    def reset(self, body: dict | None = None) -> dict:
        """Delete user documents and eval-run history (the built-in corpus is untouched)."""
        removed = 0
        if self.user_docs.exists():
            for p in sorted(self.user_docs.glob("*.md")):
                p.unlink()
                removed += 1
        had_runs = self.runs_path.exists()
        if had_runs:
            self.runs_path.unlink()
        self.rebuild()
        return {"removed_documents": removed, "cleared_eval_runs": had_runs}
