"""Ablation study: does each production technique earn its place on the golden set?"""

from __future__ import annotations

from .config import Settings
from .evals import load_golden, run_eval
from .pipeline import GroundTruth


def ablation_configs(base: Settings) -> list[tuple[str, Settings]]:
    small, large = max(10, base.chunk_size // 2), base.chunk_size * 3
    return [
        ("BM25 only", base.replace(mode="bm25", rerank=False)),
        ("Vector (TF-IDF) only", base.replace(mode="vector", rerank=False)),
        ("Hybrid (RRF)", base.replace(mode="hybrid", rerank=False)),
        ("Hybrid + reranker (default)", base),
        (f"Hybrid + reranker, chunk {small} words", base.replace(chunk_size=small, chunk_overlap=min(base.chunk_overlap, small // 2))),
        (f"Hybrid + reranker, chunk {large} words", base.replace(chunk_size=large)),
    ]


COLUMNS = [
    ("Recall@1", "recall_at_1"), ("Recall@k", "recall_at_k"), ("Evid. recall@k", "evidence_recall_at_k"),
    ("Evid. MRR", "evidence_mrr"), ("Correct", "answer_correctness"), ("Paraphrased", "correctness_paraphrased"),
    ("Acc. when answering", "answered_accuracy"),
    ("Cit. precision", "citation_precision"), ("Faithful", "faithfulness"),
    ("Refusal acc.", "refusal_accuracy"), ("Contradictions", "contradiction_detection"),
]


def stress_configs(base: Settings) -> list[tuple[str, Settings]]:
    """Top-1 stress regime: the composer only sees the first-ranked chunk, so ranking
    quality shows up directly in end-to-end correctness."""
    return [(name, s.replace(top_k=1)) for name, s in ablation_configs(base)[:4]]


def _rows(configs, items, index_dir):
    rows = []
    for name, settings in configs:
        gt = GroundTruth(settings, index_dir=index_dir)
        res = run_eval(gt, items)
        rows.append({
            "name": name,
            "settings": settings.describe(),
            "chunks": len(gt.chunks),
            "all": {k: v for k, v in res["metrics"]["all"].items()},
            "test": {k: v for k, v in res["metrics"]["test"].items()},
            "results_sha256": res["results_sha256"],
        })
    return rows


def run_ablation(base: Settings, index_dir=None) -> dict:
    items = load_golden()
    return {"questions": len(items),
            "rows": _rows(ablation_configs(base), items, index_dir),
            "stress_top1": _rows(stress_configs(base), items, index_dir)}


def format_table(ablation: dict, split: str = "all", key: str = "rows") -> str:
    head = "| Configuration | Chunks | " + " | ".join(c for c, _ in COLUMNS) + " | p50 ms |"
    sep = "|---|---:|" + "---:|" * len(COLUMNS) + "---:|"
    lines = [head, sep]
    for r in ablation[key]:
        m = r[split]
        vals = " | ".join("n/a" if m[k] is None else f"{m[k]:.3f}" for _, k in COLUMNS)
        lines.append(f"| {r['name']} | {r['chunks']} | {vals} | {m['latency_ms_p50']:.2f} |")
    return "\n".join(lines)
