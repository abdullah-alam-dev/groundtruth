"""The end-to-end engine used by the CLI, the evals, and the web app."""

from __future__ import annotations

import time
from pathlib import Path

from .answer import Answer, compose
from .config import CORPUS_DIR, INDEX_DIR, Settings, default_settings
from .ingest import build_chunks
from .retrieve import Index, Retrieval


class GroundTruth:
    def __init__(self, settings: Settings | None = None, corpus_dir: Path = CORPUS_DIR,
                 index_dir: Path | None = INDEX_DIR):
        self.settings = settings or default_settings()
        t0 = time.perf_counter()
        self.chunks, self.fingerprint, self.from_cache = build_chunks(self.settings, corpus_dir, index_dir)
        self.index = Index(self.chunks, self.settings)
        self.build_ms = (time.perf_counter() - t0) * 1000

    def retrieve(self, question: str, settings: Settings | None = None) -> Retrieval:
        return self.index.search(question, settings or self.settings)

    def ask(self, question: str, generator=None, settings: Settings | None = None) -> tuple[Answer, Retrieval, dict]:
        """Answer a question. ``settings`` may override query-time options (mode, rerank,
        thresholds); chunking options are fixed when the engine is built."""
        s = settings or self.settings
        if (s.chunk_size, s.chunk_overlap) != (self.settings.chunk_size, self.settings.chunk_overlap):
            raise ValueError("chunking settings can only be changed by building a new engine")
        t0 = time.perf_counter()
        retrieval = self.retrieve(question, s)
        t1 = time.perf_counter()
        answer = compose(question, retrieval, self.index, s, generator)
        t2 = time.perf_counter()
        timings = {"retrieve_ms": (t1 - t0) * 1000, "answer_ms": (t2 - t1) * 1000, "total_ms": (t2 - t0) * 1000}
        return answer, retrieval, timings

    def trace(self, question: str, generator=None, settings: Settings | None = None) -> dict:
        """JSON-ready record of every stage, for the dashboard."""
        s = settings or self.settings
        answer, r, timings = self.ask(question, generator, s)

        def hit(h):
            return {"chunk_id": h.chunk.chunk_id, "score": round(h.score, 6), "rank": h.rank}

        cited = {c.chunk_id for s in answer.sentences for c in s.citations}
        shown = {h.chunk.chunk_id for h in r.results} | cited
        shown |= {c["chunk_id"] for x in answer.contradictions for c in x["claims"]}
        return {
            "question": question,
            "settings": {k: v for k, v in s.describe().items() if k != "extra_docs"},
            "query_terms": r.query_terms,
            "stages": {
                "bm25": [hit(h) for h in r.bm25[:10]],
                "vector": [hit(h) for h in r.vector[:10]],
                "fused": [{**f, "rrf": round(f["rrf"], 6)} for f in r.fused[:10]],
                "reranked": [
                    {**x, "score": round(x["score"], 6),
                     "features": {k: round(v, 4) for k, v in x["features"].items()},
                     "contributions": {k: round(v, 4) for k, v in x["contributions"].items()}}
                    for x in r.reranked[:10]
                ],
                "final": [{**hit(h), "coverage": round(r.coverage[h.chunk.chunk_id], 4)} for h in r.results],
            },
            "answer": answer.to_dict(),
            "chunks": {
                cid: {"doc_id": c.doc_id, "title": c.title, "date": c.date,
                      "sections": list(c.sections), "text": c.text}
                for cid in sorted(shown) for c in [self.index.by_id[cid]]
            },
            "timings": {k: round(v, 2) for k, v in timings.items()},
        }
