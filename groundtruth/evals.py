"""Deterministic golden-set evaluation and the CI quality gate.

No LLM judge anywhere: every metric is computed by plain code from the golden
file, the retrieved chunks, and the answer object.
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from .config import CORPUS_DIR, EVALS_DIR
from .ingest import load_documents
from .pipeline import GroundTruth
from .text import numbers, tokenize

GOLDEN_PATH = EVALS_DIR / "golden.jsonl"
BASELINE_PATH = EVALS_DIR / "baseline.json"
RESULTS_DIR = EVALS_DIR / "results"
KINDS = ("answerable", "near_duplicate", "contradiction", "refuse")

# Metric name -> direction. Latency is reported but never gated (it is machine-dependent).
GATED_METRICS = {
    "recall_at_1": "higher",
    "recall_at_k": "higher",
    "mrr": "higher",
    "evidence_recall_at_k": "higher",
    "evidence_mrr": "higher",
    "answer_correctness": "higher",
    "citation_precision": "higher",
    "citation_coverage": "higher",
    "faithfulness": "higher",
    "refusal_accuracy": "higher",
    "contradiction_detection": "higher",
    "correctness_paraphrased": "higher",
    "answered_accuracy": "higher",
}

# Questions whose content terms mostly appear verbatim in their gold document are easy for
# lexical retrieval. Correctness is reported separately for "paraphrased" questions
# (overlap below this cut) so a golden set written in the documents' own words cannot
# silently inflate the headline number.
PARAPHRASE_OVERLAP = 0.75


@dataclass
class GoldenItem:
    id: str
    kind: str
    question: str
    relevant_docs: list[str]
    facts: list[str]
    forbidden: list[str] = field(default_factory=list)

    @property
    def split(self) -> str:
        """Fixed hash split: ~1/3 dev (used for tuning), ~2/3 held-out test."""
        return "dev" if int(hashlib.sha256(self.id.encode()).hexdigest(), 16) % 3 == 0 else "test"


def load_golden(path: Path = GOLDEN_PATH) -> list[GoldenItem]:
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(GoldenItem(**json.loads(line)))
    return items


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def validate_golden(items: list[GoldenItem], corpus_dir: Path = CORPUS_DIR) -> list[str]:
    """Structural checks that keep the golden set honest. Returns a list of problems."""
    from .config import Settings

    docs = {d.doc_id: _norm(" ".join(t for _, t in d.sections)) for d in load_documents(Settings(), corpus_dir)}
    problems = []
    ids = [i.id for i in items]
    if len(set(ids)) != len(ids):
        problems.append("duplicate ids")
    seen_q = set()
    for it in items:
        if it.kind not in KINDS:
            problems.append(f"{it.id}: unknown kind {it.kind}")
        if _norm(it.question) in seen_q:
            problems.append(f"{it.id}: duplicate question")
        seen_q.add(_norm(it.question))
        for d in it.relevant_docs:
            if d not in docs:
                problems.append(f"{it.id}: unknown doc {d}")
        if it.kind == "refuse":
            if it.relevant_docs or it.facts:
                problems.append(f"{it.id}: refuse items must have no docs/facts")
            continue
        if not it.relevant_docs or not it.facts:
            problems.append(f"{it.id}: answerable items need docs and facts")
        for fact in it.facts:
            if not any(_norm(fact) in docs.get(d, "") for d in it.relevant_docs):
                problems.append(f"{it.id}: fact {fact!r} not found verbatim in its relevant docs")
        for bad in it.forbidden:
            if any(_norm(bad) in docs.get(d, "") for d in it.relevant_docs):
                problems.append(f"{it.id}: forbidden {bad!r} occurs in a relevant doc")
        if it.kind == "contradiction" and len(it.relevant_docs) < 2:
            problems.append(f"{it.id}: contradiction needs two docs")
    return problems


def lexical_overlap(question: str, doc_texts: list[str]) -> float | None:
    """Share of the question's content terms that appear anywhere in its gold documents."""
    from .text import query_tokens

    q = set(query_tokens(question))
    if not q or not doc_texts:
        return None
    vocab = set(tokenize(" ".join(doc_texts)))
    return round(len(q & vocab) / len(q), 4)


def strict_faithful(sentence: str, cited_spans: list[str]) -> bool:
    """Independent, stricter re-check used only for the faithfulness metric:
    every content token and every number of the sentence must appear in one cited span."""
    toks = set(tokenize(sentence))
    nums = numbers(sentence)
    return any(toks <= set(tokenize(span)) and nums <= numbers(span) for span in cited_spans)


def evaluate_item(gt: GroundTruth, item: GoldenItem) -> dict:
    answer, retrieval, timings = gt.ask(item.question)
    k = gt.settings.top_k
    docs_ranked = list(dict.fromkeys(h.chunk.doc_id for h in retrieval.results[:k]))
    rel = set(item.relevant_docs)
    recall = (len(rel & set(docs_ranked)) / len(rel)) if rel else None
    rr = None
    if rel:
        rr = 0.0
        for h in retrieval.results[:k]:
            if h.chunk.doc_id in rel:
                rr = 1.0 / h.rank
                break
    recall1 = None
    if rel:
        first = retrieval.results[0].chunk.doc_id if retrieval.results else None
        recall1 = len(rel & {first}) / len(rel) if len(rel) == 1 else float(first in rel)
    # Evidence-level retrieval: rank of the first retrieved chunk (from a relevant doc)
    # whose text contains each gold fact. Stricter than doc-level recall.
    fact_rr = []
    for fact in item.facts:
        rank = next((h.rank for h in retrieval.results[:k]
                     if h.chunk.doc_id in rel and _norm(fact) in _norm(h.chunk.text)), None)
        fact_rr.append(1.0 / rank if rank else 0.0)
    ev_recall = (sum(1 for x in fact_rr if x > 0) / len(fact_rr)) if fact_rr else None
    ev_rr = (sum(fact_rr) / len(fact_rr)) if fact_rr else None
    text = _norm(answer.text)
    facts_found = [f for f in item.facts if _norm(f) in text] if not answer.refused else []
    forbidden_found = [f for f in item.forbidden if _norm(f) in text] if not answer.refused else []
    if item.kind == "refuse":
        correct = answer.refused
    elif item.kind == "contradiction":
        correct = (not answer.refused and len(facts_found) == len(item.facts) and bool(answer.contradictions))
    else:
        correct = (not answer.refused and len(facts_found) == len(item.facts) and not forbidden_found)
    cited = [c.chunk_id for s in answer.sentences for c in s.citations]
    cited_docs = [gt.index.by_id[c].doc_id for c in cited]
    faithful = [
        strict_faithful(s.text, [gt.index.by_id[c.chunk_id].text[c.start:c.end] for c in s.citations])
        for s in answer.sentences
    ]
    gold_texts = [" ".join([c.title, *c.sections, c.text]) for c in gt.chunks if c.doc_id in rel]
    return {
        "id": item.id, "kind": item.kind, "split": item.split, "question": item.question,
        "lexical_overlap": lexical_overlap(item.question, gold_texts),
        "refused": answer.refused, "correct": correct, "answer": answer.text,
        "facts_found": facts_found, "forbidden_found": forbidden_found,
        "retrieved_docs": docs_ranked, "recall": recall, "rr": rr, "recall1": recall1,
        "evidence_recall": ev_recall, "evidence_rr": ev_rr,
        "citations": cited, "relevant_citations": sum(d in rel for d in cited_docs),
        "sentences": len(answer.sentences),
        "cited_sentences": sum(1 for s in answer.sentences if s.citations),
        "faithful_sentences": sum(faithful),
        "flagged": len(answer.flagged),
        "contradictions": len(answer.contradictions),
        "confidence": round(answer.confidence, 4),
        "latency_ms": timings["total_ms"],
    }


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def aggregate(records: list[dict]) -> dict:
    if not records:
        return {}
    answered_relevant = [r for r in records if r["kind"] != "refuse" and not r["refused"]]
    total_cites = sum(len(r["citations"]) for r in answered_relevant)
    total_sents = sum(r["sentences"] for r in records)
    should_answer = [r for r in records if r["kind"] != "refuse"]
    should_refuse = [r for r in records if r["kind"] == "refuse"]
    contra = [r for r in records if r["kind"] == "contradiction"]
    lat = sorted(r["latency_ms"] for r in records)
    m = {
        "n": len(records),
        "recall_at_1": _mean([r["recall1"] for r in records]),
        "recall_at_k": _mean([r["recall"] for r in records]),
        "mrr": _mean([r["rr"] for r in records]),
        "evidence_recall_at_k": _mean([r["evidence_recall"] for r in records]),
        "evidence_mrr": _mean([r["evidence_rr"] for r in records]),
        "answer_correctness": _mean([float(r["correct"]) for r in records]),
        "citation_precision": round(sum(r["relevant_citations"] for r in answered_relevant) / total_cites, 4) if total_cites else None,
        "citation_coverage": round(sum(r["cited_sentences"] for r in records) / total_sents, 4) if total_sents else None,
        "faithfulness": round(sum(r["faithful_sentences"] for r in records) / total_sents, 4) if total_sents else None,
        # When the system does answer, how often is the answer right? (wrong = hallucination risk)
        "answered_accuracy": _mean([float(r["correct"]) for r in records if not r["refused"]]),
        "refusal_accuracy": _mean([float(r["refused"] == (r["kind"] == "refuse")) for r in records]),
        "refusal_recall": _mean([float(r["refused"]) for r in should_refuse]),
        "false_refusal_rate": _mean([float(r["refused"]) for r in should_answer]),
        "contradiction_detection": _mean([float(r["contradictions"] > 0) for r in contra]),
        "correctness_lexical": _mean([float(r["correct"]) for r in records
                                      if r.get("lexical_overlap") is not None and r["lexical_overlap"] >= PARAPHRASE_OVERLAP]),
        "correctness_paraphrased": _mean([float(r["correct"]) for r in records
                                          if r.get("lexical_overlap") is not None and r["lexical_overlap"] < PARAPHRASE_OVERLAP]),
        "n_paraphrased": sum(1 for r in records if r.get("lexical_overlap") is not None and r["lexical_overlap"] < PARAPHRASE_OVERLAP),
        "by_kind": {k: _mean([float(r["correct"]) for r in records if r["kind"] == k]) for k in KINDS},
        "latency_ms_p50": round(statistics.median(lat), 2),
        "latency_ms_p95": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 2),
    }
    return m


def run_eval(gt: GroundTruth, items: list[GoldenItem] | None = None) -> dict:
    items = items if items is not None else load_golden()
    records = [evaluate_item(gt, it) for it in items]
    deterministic = [{k: v for k, v in r.items() if k != "latency_ms"} for r in records]
    digest = hashlib.sha256(json.dumps(deterministic, sort_keys=True).encode()).hexdigest()
    return {
        "settings": gt.settings.describe(),
        "index_fingerprint": gt.fingerprint,
        "results_sha256": digest,
        "metrics": {
            "all": aggregate(records),
            "dev": aggregate([r for r in records if r["split"] == "dev"]),
            "test": aggregate([r for r in records if r["split"] == "test"]),
        },
        "records": records,
    }


def gate(metrics: dict, baseline: dict, tolerance: float = 0.0) -> list[str]:
    """Compare metrics with the stored baseline. Returns human-readable failures."""
    failures = []
    for name, direction in GATED_METRICS.items():
        if name not in baseline:
            continue
        cur, base = metrics.get(name), baseline[name]
        if cur is None:
            failures.append(f"{name}: missing (baseline {base})")
        elif direction == "higher" and cur < base - tolerance:
            failures.append(f"{name}: {cur:.4f} < baseline {base:.4f}")
    return failures


def baseline_from(result: dict) -> dict:
    return {k: result["metrics"]["all"][k] for k in GATED_METRICS}


def format_scorecard(result: dict) -> str:
    rows = [
        ("Doc recall@1", "recall_at_1"), ("Doc recall@5", "recall_at_k"), ("Doc MRR", "mrr"),
        ("Evidence recall@5", "evidence_recall_at_k"), ("Evidence MRR", "evidence_mrr"),
        ("Answer correctness", "answer_correctness"), ("Citation precision", "citation_precision"),
        ("Citation coverage", "citation_coverage"), ("Faithfulness", "faithfulness"),
        ("Correctness: high-overlap questions", "correctness_lexical"),
        ("Correctness: paraphrased questions", "correctness_paraphrased"),
        ("Accuracy when it answers", "answered_accuracy"),
        ("Refusal accuracy", "refusal_accuracy"), ("Refusal recall (must-refuse)", "refusal_recall"),
        ("False-refusal rate", "false_refusal_rate"), ("Contradiction detection", "contradiction_detection"),
    ]
    m = result["metrics"]
    out = ["| Metric | All | Dev | Test (held-out) |", "|---|---:|---:|---:|"]

    def f(v):
        return "n/a" if v is None else f"{v:.3f}"

    out.append(f"| Questions | {m['all']['n']} | {m['dev']['n']} | {m['test']['n']} |")
    out.append(f"| Paraphrased questions (overlap < {PARAPHRASE_OVERLAP}) | {m['all']['n_paraphrased']} | "
               f"{m['dev']['n_paraphrased']} | {m['test']['n_paraphrased']} |")
    for label, key in rows:
        out.append(f"| {label} | {f(m['all'][key])} | {f(m['dev'][key])} | {f(m['test'][key])} |")
    for k in KINDS:
        out.append(f"| Correct: {k.replace('_', '-')} | {f(m['all']['by_kind'][k])} | "
                   f"{f(m['dev']['by_kind'][k])} | {f(m['test']['by_kind'][k])} |")
    out.append(f"| Latency p50 / p95 (ms) | {m['all']['latency_ms_p50']} / {m['all']['latency_ms_p95']} | | |")
    return "\n".join(out)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
