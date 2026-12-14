"""Browser entry point: the same API as app.py, served from Pyodide with no server.

The dashboard calls ``handle(method, path, body_json)`` instead of ``fetch``. User
documents and eval-run history live under ``state_dir``, which the page mounts on
IndexedDB (Emscripten IDBFS) and syncs after every write, so they survive reloads.

Browser constraints: no sockets, so the optional LLM generator is unavailable and the
extractive generator answers every question; no threads are used anywhere.
"""

from __future__ import annotations

import json
from pathlib import Path

from groundtruth.router import Router

# Requests that change persistent state; the page syncs IndexedDB after these only.
def _is_write(method: str, path: str) -> bool:
    method = method.upper()
    return ((method == "POST" and path in ("/api/documents", "/api/eval", "/api/reset"))
            or (method == "DELETE" and path.startswith("/api/documents/")))
_router: Router | None = None


def init(state_dir: str) -> str:
    """Build the engine once; returns a JSON summary for the loading screen."""
    global _router
    state = Path(state_dir)
    # No LLM in the browser: an OpenAI-compatible provider needs sockets.
    _router = Router(state / "user_docs", state / "eval_runs.json", llm_factory=lambda: None)
    return json.dumps(_router.health())


def handle(method: str, path: str, body_json: str | None = None) -> str:
    """Route one request. Returns JSON: {"status": int, "body": ..., "write": bool}."""
    if _router is None:
        return json.dumps({"status": 503, "body": {"detail": "engine not initialised"}, "write": False})
    try:
        body = json.loads(body_json) if body_json else None
    except ValueError:
        return json.dumps({"status": 422, "body": {"detail": "request body is not valid JSON"}, "write": False})
    if body is not None and not isinstance(body, dict):
        return json.dumps({"status": 422, "body": {"detail": "request body must be a JSON object"}, "write": False})
    status, payload = _router.handle(method, path, body)
    return json.dumps({"status": status, "body": payload,
                       "write": _is_write(method, path) and status < 400})
