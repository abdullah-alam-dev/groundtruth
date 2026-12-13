"""Pipeline settings. One frozen dataclass, so every run is fully described by it."""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "corpus"
EVALS_DIR = ROOT / "evals"
INDEX_DIR = ROOT / ".gt_index"

# Reranker feature weights. Each feature is scaled to [0, 1]; the weights sum to 1
# so the final rerank score is also in [0, 1]. Chosen on the *dev* split only.
DEFAULT_RERANK_WEIGHTS = {
    "coverage": 0.40,   # IDF-weighted share of query terms present in the chunk
    "phrase": 0.15,     # share of adjacent query-term pairs found adjacent in the chunk
    "title": 0.20,      # IDF-weighted share of query terms in the doc title / headings
    "fusion": 0.20,     # first-stage RRF score, normalised by the best candidate
    "recency": 0.05,    # document date, min-max scaled across the corpus
}


@dataclass(frozen=True)
class Settings:
    chunk_size: int = 40          # target words per chunk (sentence-aligned)
    chunk_overlap: int = 10       # words of trailing context repeated in the next chunk
    mode: str = "hybrid"          # "bm25" | "vector" | "hybrid"
    rerank: bool = True
    candidates: int = 20          # first-stage candidates passed to fusion / reranker
    top_k: int = 5                # chunks handed to the answer composer
    rrf_k: int = 60               # reciprocal rank fusion constant
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rerank_weights: dict = field(default_factory=lambda: dict(DEFAULT_RERANK_WEIGHTS))
    # Refuse when the best chunk covers less than this IDF-weighted share of the question.
    refuse_threshold: float = 0.55
    # Minimum query coverage for an individual sentence to be used in an answer.
    sentence_threshold: float = 0.30
    max_sentences: int = 3
    # Faithfulness: share of a sentence's content tokens that must appear in its cited chunk.
    support_threshold: float = 0.80
    extra_docs: tuple = ()        # extra directories / files of .txt or .md documents

    def replace(self, **changes) -> "Settings":
        return dataclasses.replace(self, **changes)

    def describe(self) -> dict:
        d = dataclasses.asdict(self)
        d["extra_docs"] = [str(p) for p in self.extra_docs]
        return d


def default_settings() -> Settings:
    """Settings, optionally extended with extra document folders from GROUNDTRUTH_DOCS."""
    extra = os.environ.get("GROUNDTRUTH_DOCS", "")
    paths = tuple(p for p in extra.split(os.pathsep) if p.strip())
    return Settings(extra_docs=paths)
