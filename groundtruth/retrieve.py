"""Hybrid retrieval: BM25 + TF-IDF cosine, reciprocal rank fusion, transparent reranker.

Every stage keeps its scores so the dashboard and the evals can show exactly why
a chunk was (or was not) retrieved.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import date

from .config import Settings
from .ingest import Chunk
from .text import query_tokens, tokenize


def _dedupe(tokens: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int  # 1-based


@dataclass
class Retrieval:
    query: str
    query_terms: list[str]
    bm25: list[Hit]
    vector: list[Hit]
    fused: list[dict]
    reranked: list[dict]
    results: list[Hit]         # final top-k, in order
    confidence: float          # best IDF-weighted query coverage among results
    coverage: dict = field(default_factory=dict)  # chunk_id -> coverage


class Index:
    """In-memory lexical index over chunks (BM25 statistics + TF-IDF vectors)."""

    def __init__(self, chunks: list[Chunk], settings: Settings):
        self.chunks = chunks
        self.settings = settings
        self.by_id = {c.chunk_id: c for c in chunks}
        self.tokens = [tokenize(c.context) for c in chunks]
        self.token_sets = [set(t) for t in self.tokens]
        self.title_sets = [set(tokenize(" ".join([c.title, *c.sections]))) for c in chunks]
        self.n = len(chunks)
        self.lengths = [len(t) for t in self.tokens]
        self.avgdl = (sum(self.lengths) / self.n) if self.n else 0.0
        self.df: Counter = Counter()
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, toks in enumerate(self.tokens):
            for term, tf in sorted(Counter(toks).items()):
                self.df[term] += 1
                self.postings.setdefault(term, []).append((i, tf))
        # TF-IDF document vectors: sublinear tf, smoothed idf, L2-normalised.
        self.vectors: list[dict[str, float]] = []
        for toks in self.tokens:
            vec = {t: (1.0 + math.log(tf)) * self.tfidf_idf(t) for t, tf in sorted(Counter(toks).items())}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.vectors.append({t: v / norm for t, v in vec.items()})
        ords = [date.fromisoformat(c.date).toordinal() for c in chunks if c.date]
        self.date_min = min(ords) if ords else 0
        self.date_max = max(ords) if ords else 0

    # ---- term weights -------------------------------------------------------
    def bm25_idf(self, term: str) -> float:
        """Okapi BM25 idf (Lucene variant, always positive). Unknown terms get the max."""
        df = self.df.get(term, 0)
        return math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))

    def tfidf_idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log((1.0 + self.n) / (1.0 + df)) + 1.0

    # ---- first-stage retrievers ---------------------------------------------
    def bm25_scores(self, terms: list[str]) -> dict[int, float]:
        k1, b = self.settings.bm25_k1, self.settings.bm25_b
        scores: dict[int, float] = {}
        for term in terms:
            idf = self.bm25_idf(term)
            for i, tf in self.postings.get(term, ()):
                norm = tf + k1 * (1.0 - b + b * self.lengths[i] / self.avgdl)
                scores[i] = scores.get(i, 0.0) + idf * tf * (k1 + 1.0) / norm
        return scores

    def vector_scores(self, terms_with_repeats: list[str]) -> dict[int, float]:
        q = {t: (1.0 + math.log(tf)) * self.tfidf_idf(t) for t, tf in sorted(Counter(terms_with_repeats).items())}
        qn = math.sqrt(sum(v * v for v in q.values())) or 1.0
        scores: dict[int, float] = {}
        for term, w in q.items():
            for i, _ in self.postings.get(term, ()):
                scores[i] = scores.get(i, 0.0) + (w / qn) * self.vectors[i][term]
        return scores

    def _ranked(self, scores: dict[int, float], limit: int) -> list[Hit]:
        order = sorted(scores.items(), key=lambda kv: (-kv[1], self.chunks[kv[0]].chunk_id))
        return [Hit(self.chunks[i], s, r + 1) for r, (i, s) in enumerate(order[:limit]) if s > 0]

    # ---- reranker features ----------------------------------------------------
    def coverage(self, terms: list[str], i: int) -> float:
        """IDF-weighted share of query terms present in chunk ``i`` (title, headings, text)."""
        total = sum(self.bm25_idf(t) for t in terms)
        if total <= 0:
            return 0.0
        return sum(self.bm25_idf(t) for t in terms if t in self.token_sets[i]) / total

    def features(self, terms: list[str], i: int, fusion_norm: float) -> dict[str, float]:
        total = sum(self.bm25_idf(t) for t in terms) or 1.0
        title = sum(self.bm25_idf(t) for t in terms if t in self.title_sets[i]) / total
        pairs = list(zip(terms, terms[1:]))
        if pairs:
            doc_pairs = set(zip(self.tokens[i], self.tokens[i][1:]))
            phrase = sum(1 for p in pairs if p in doc_pairs) / len(pairs)
        else:
            phrase = 0.0
        c = self.chunks[i]
        if c.date and self.date_max > self.date_min:
            recency = (date.fromisoformat(c.date).toordinal() - self.date_min) / (self.date_max - self.date_min)
        else:
            recency = 0.0
        return {
            "coverage": self.coverage(terms, i),
            "phrase": phrase,
            "title": title,
            "fusion": fusion_norm,
            "recency": recency,
        }

    # ---- full pipeline ----------------------------------------------------------
    def search(self, query: str, settings: Settings | None = None) -> Retrieval:
        s = settings or self.settings
        all_terms = query_tokens(query)
        terms = _dedupe(all_terms)
        idx_of = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        bm25 = self._ranked(self.bm25_scores(terms), s.candidates)
        vector = self._ranked(self.vector_scores(all_terms), s.candidates)

        lists = {"bm25": bm25, "vector": vector}
        used = ["bm25", "vector"] if s.mode == "hybrid" else [s.mode]
        if s.mode not in ("bm25", "vector", "hybrid"):
            raise ValueError(f"unknown retrieval mode: {s.mode}")
        rrf: dict[str, float] = {}
        ranks: dict[str, dict[str, int]] = {}
        for name in used:
            for h in lists[name]:
                cid = h.chunk.chunk_id
                rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (s.rrf_k + h.rank)
                ranks.setdefault(cid, {})[name] = h.rank
        fused_order = sorted(rrf.items(), key=lambda kv: (-kv[1], kv[0]))[: s.candidates]
        fused = [
            {"chunk_id": cid, "rrf": score, "rank": r + 1,
             "bm25_rank": ranks[cid].get("bm25"), "vector_rank": ranks[cid].get("vector")}
            for r, (cid, score) in enumerate(fused_order)
        ]

        best = fused_order[0][1] if fused_order else 1.0
        reranked: list[dict] = []
        if s.rerank:
            w = s.rerank_weights
            for f in fused:
                feats = self.features(terms, idx_of[f["chunk_id"]], f["rrf"] / best)
                contrib = {k: w[k] * v for k, v in feats.items()}
                reranked.append({"chunk_id": f["chunk_id"], "score": sum(contrib[k] for k in w),
                                 "first_stage_rank": f["rank"], "features": feats,
                                 "contributions": contrib})
            reranked.sort(key=lambda r: (-r["score"], r["chunk_id"]))
            for r, item in enumerate(reranked):
                item["rank"] = r + 1
            final = [(item["chunk_id"], item["score"]) for item in reranked[: s.top_k]]
        else:
            final = [(f["chunk_id"], f["rrf"]) for f in fused[: s.top_k]]

        results = [Hit(self.by_id[cid], score, r + 1) for r, (cid, score) in enumerate(final)]
        cov = {h.chunk.chunk_id: self.coverage(terms, idx_of[h.chunk.chunk_id]) for h in results}
        confidence = max(cov.values()) if cov else 0.0
        return Retrieval(query, terms, bm25, vector, fused, reranked, results, confidence, cov)
