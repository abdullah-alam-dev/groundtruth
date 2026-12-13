"""Command-line interface: ask, eval, gate, ablate, index."""

from __future__ import annotations

import argparse
import json
import sys
import textwrap

from .config import Settings, default_settings
from .evals import (BASELINE_PATH, RESULTS_DIR, baseline_from, format_scorecard, gate, load_golden,
                    run_eval, save_json, validate_golden)


def _settings(args, builtin_only: bool = False):
    # Evals, gate and ablation always use the built-in corpus so results are reproducible.
    s = Settings() if builtin_only else default_settings()
    changes = {}
    if getattr(args, "mode", None):
        changes["mode"] = args.mode
    if getattr(args, "no_rerank", False):
        changes["rerank"] = False
    if getattr(args, "chunk_size", None):
        changes["chunk_size"] = args.chunk_size
    if getattr(args, "refuse_threshold", None) is not None:
        changes["refuse_threshold"] = args.refuse_threshold
    if getattr(args, "docs", None):
        changes["extra_docs"] = tuple(args.docs)
    return s.replace(**changes) if changes else s


def _add_overrides(p):
    p.add_argument("--mode", choices=["bm25", "vector", "hybrid"], help="first-stage retrieval mode")
    p.add_argument("--no-rerank", action="store_true", help="disable the reranker")
    p.add_argument("--chunk-size", type=int, help="target words per chunk")
    p.add_argument("--refuse-threshold", type=float, help="retrieval confidence needed to answer")


def cmd_ask(args) -> int:
    from .pipeline import GroundTruth

    gt = GroundTruth(_settings(args))
    generator = None
    if args.llm:
        from .llm import OpenAICompatibleGenerator

        generator = OpenAICompatibleGenerator.from_env()
        if generator is None:
            print("--llm given but no LLM is configured (see groundtruth/llm.py).", file=sys.stderr)
            return 2
    answer, retrieval, _ = gt.ask(args.question, generator)
    if args.json:
        print(json.dumps(gt.trace(args.question, generator), indent=2))
        return 0
    print(f"Q: {args.question}\n")
    if answer.refused:
        print(f"REFUSED: {answer.text}\n  reason: {answer.refusal_reason}")
    for s in answer.sentences:
        cites = ", ".join(c.chunk_id for c in s.citations)
        print(textwrap.fill(f"{s.text} [{cites}]", 100))
    for c in answer.contradictions:
        print("\nCONFLICT between sources:")
        for claim in c["claims"]:
            print(f"  - ({claim['date'] or 'undated'}) {claim['text']} [{claim['chunk_id']}]")
    for s in answer.flagged:
        print(f"\nFLAGGED (dropped): {s.text}  ({s.reason})")
    print(f"\nretrieval confidence {answer.confidence:.2f}; top chunks: "
          + ", ".join(h.chunk.chunk_id for h in retrieval.results))
    return 0


def cmd_eval(args) -> int:
    from .pipeline import GroundTruth

    items = load_golden()
    problems = validate_golden(items)
    if problems:
        print("Golden set is invalid:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    result = run_eval(GroundTruth(_settings(args, True)), items)
    print(format_scorecard(result))
    print(f"\nresults sha256: {result['results_sha256']}")
    if args.verbose:
        for r in result["records"]:
            if not r["correct"]:
                print(f"  MISS {r['id']} [{r['kind']}/{r['split']}] {r['question']}\n       -> {r['answer'][:140]}")
    if args.save:
        save_json(result, RESULTS_DIR / "scorecard.json")
        (RESULTS_DIR / "scorecard.md").write_text(format_scorecard(result) + f"\n\nresults sha256: `{result['results_sha256']}`\n",
                                                 encoding="utf-8", newline="\n")
        print(f"saved {RESULTS_DIR / 'scorecard.json'}")
    return 0


def cmd_gate(args) -> int:
    from .pipeline import GroundTruth

    result = run_eval(GroundTruth(_settings(args, True)))
    current = result["metrics"]["all"]
    if args.update_baseline:
        save_json(baseline_from(result), BASELINE_PATH)
        print(f"baseline written to {BASELINE_PATH}")
        return 0
    if not BASELINE_PATH.exists():
        print("no baseline found; run `groundtruth gate --update-baseline` first", file=sys.stderr)
        return 2
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    failures = gate(current, baseline, args.tolerance)
    for name in baseline:
        print(f"  {name:<24} {current.get(name)!s:>8}  (baseline {baseline[name]})")
    if failures:
        print("\nGATE FAILED:\n  " + "\n  ".join(failures))
        return 1
    print("\nGATE PASSED")
    return 0


def cmd_ablate(args) -> int:
    from .ablate import format_table, run_ablation

    result = run_ablation(_settings(args, True))
    print(format_table(result, "all"))
    print("\nHeld-out test split only:\n")
    print(format_table(result, "test"))
    print("\nTop-1 stress regime (answer composed from the first-ranked chunk only), all questions:\n")
    print(format_table(result, "all", "stress_top1"))
    if args.save:
        save_json(result, RESULTS_DIR / "ablation.json")
        (RESULTS_DIR / "ablation.md").write_text(
            "## All questions\n\n" + format_table(result, "all") + "\n\n## Held-out test split\n\n"
            + format_table(result, "test") + "\n\n## Top-1 stress regime (all questions)\n\n"
            + format_table(result, "all", "stress_top1") + "\n", encoding="utf-8", newline="\n")
        print(f"saved {RESULTS_DIR / 'ablation.json'}")
    return 0


README_BLOCKS = {"SCORECARD": "scorecard.md", "ABLATION": "ablation.md"}


def sync_readme(text: str) -> str:
    """Replace the generated blocks in README text with the saved result tables."""
    import re

    for marker, name in README_BLOCKS.items():
        body = (RESULTS_DIR / name).read_text(encoding="utf-8").strip()
        pattern = re.compile(rf"(<!-- {marker}:START -->\n).*?(\n<!-- {marker}:END -->)", re.S)
        if not pattern.search(text):
            raise ValueError(f"README is missing the {marker} markers")
        text = pattern.sub(lambda m: m.group(1) + body + m.group(2), text)
    return text


def cmd_sync_readme(args) -> int:
    from .config import ROOT

    path = ROOT / "README.md"
    path.write_text(sync_readme(path.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    print(f"updated {path} from {', '.join(README_BLOCKS.values())}")
    return 0


def cmd_index(args) -> int:
    from .pipeline import GroundTruth

    gt = GroundTruth(_settings(args))
    docs = len({c.doc_id for c in gt.chunks})
    src = "cache" if gt.from_cache else "fresh build"
    print(f"{docs} documents -> {len(gt.chunks)} chunks ({src}, {gt.build_ms:.0f} ms), fingerprint {gt.fingerprint}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="groundtruth", description="RAG that proves every sentence.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ask", help="answer a question with citations")
    p.add_argument("question")
    p.add_argument("--json", action="store_true", help="print the full retrieval/answer trace")
    p.add_argument("--llm", action="store_true", help="draft with the configured LLM (still citation-enforced)")
    p.add_argument("--docs", nargs="*", help="extra folders/files of .md/.txt documents")
    _add_overrides(p)
    p.set_defaults(func=cmd_ask)
    p = sub.add_parser("eval", help="run the golden set and print the scorecard")
    p.add_argument("--save", action="store_true", help="write evals/results/scorecard.json")
    p.add_argument("-v", "--verbose", action="store_true", help="list every miss")
    _add_overrides(p)
    p.set_defaults(func=cmd_eval)
    p = sub.add_parser("gate", help="exit non-zero if metrics fall below the stored baseline")
    p.add_argument("--tolerance", type=float, default=0.0)
    p.add_argument("--update-baseline", action="store_true")
    _add_overrides(p)
    p.set_defaults(func=cmd_gate)
    p = sub.add_parser("ablate", help="compare retrieval configurations on the golden set")
    p.add_argument("--save", action="store_true")
    p.set_defaults(func=cmd_ablate)
    p = sub.add_parser("sync-readme", help="copy the saved scorecard/ablation tables into README.md")
    p.set_defaults(func=cmd_sync_readme)
    p = sub.add_parser("index", help="build (or load) the chunk index and report stats")
    p.add_argument("--docs", nargs="*")
    _add_overrides(p)
    p.set_defaults(func=cmd_index)
    args = parser.parse_args(argv)
    return args.func(args)
