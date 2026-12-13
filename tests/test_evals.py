import json
from collections import Counter

import pytest

from groundtruth import cli
from groundtruth.evals import (BASELINE_PATH, GATED_METRICS, GoldenItem, aggregate, baseline_from,
                               evaluate_item, gate, load_golden, run_eval, strict_faithful,
                               validate_golden)


def test_golden_set_is_valid_and_large_enough():
    items = load_golden()
    assert validate_golden(items) == []
    kinds = Counter(i.kind for i in items)
    assert len(items) >= 100
    assert kinds["refuse"] >= 20 and kinds["contradiction"] >= 10 and kinds["near_duplicate"] >= 10


def test_validator_catches_fact_not_in_relevant_doc():
    bad = GoldenItem("x1", "answerable", "Q?", ["aurora/team"], ["Dr. Somebody Else"])
    assert any("not found verbatim" in p for p in validate_golden([bad]))
    bad2 = GoldenItem("x2", "refuse", "Q2?", ["aurora/team"], [])
    assert any("must have no docs" in p for p in validate_golden([bad2]))


def test_dev_test_split_is_fixed_and_held_out_majority():
    items = load_golden()
    splits = Counter(i.split for i in items)
    assert splits["test"] > splits["dev"] > 0
    assert GoldenItem("q001", "refuse", "", [], []).split == GoldenItem("q001", "answerable", "x", [], []).split


def test_strict_faithfulness_check():
    assert strict_faithful("The port is 7410.", ["After installation the port is 7410 by default."])
    assert not strict_faithful("The port is 7400.", ["After installation the port is 7410 by default."])
    assert not strict_faithful("The port is fast.", ["The port is 7410."])


def _rec(**kw):
    base = dict(kind="answerable", split="test", refused=False, correct=True, recall=1.0, rr=1.0, recall1=1.0,
                evidence_recall=1.0, evidence_rr=1.0, citations=["a"], relevant_citations=1, sentences=1,
                cited_sentences=1, faithful_sentences=1, contradictions=0, latency_ms=1.0)
    base.update(kw)
    return base


def test_aggregate_metrics_hand_checked():
    recs = [
        _rec(),
        _rec(correct=False, rr=0.5, recall1=0.0, citations=["a", "b"], relevant_citations=1, sentences=2,
             cited_sentences=2, faithful_sentences=1),
        _rec(kind="refuse", refused=True, recall=None, rr=None, recall1=None, evidence_recall=None,
             evidence_rr=None, citations=[], relevant_citations=0, sentences=0, cited_sentences=0, faithful_sentences=0),
        _rec(kind="refuse", refused=False, correct=False, recall=None, rr=None, recall1=None, evidence_recall=None,
             evidence_rr=None, citations=["z"], relevant_citations=0, sentences=1, cited_sentences=1, faithful_sentences=1),
        _rec(kind="contradiction", contradictions=1),
    ]
    m = aggregate(recs)
    assert m["n"] == 5
    assert m["answer_correctness"] == pytest.approx(3 / 5)
    assert m["mrr"] == pytest.approx((1 + 0.5 + 1) / 3, abs=1e-4)
    assert m["recall_at_1"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["citation_precision"] == pytest.approx(3 / 4)   # refuse items excluded from precision
    assert m["faithfulness"] == pytest.approx(4 / 5)
    assert m["refusal_recall"] == 0.5 and m["false_refusal_rate"] == 0.0
    assert m["refusal_accuracy"] == pytest.approx(4 / 5)
    assert m["contradiction_detection"] == 1.0
    assert m["by_kind"]["refuse"] == 0.5


def test_evaluate_item_scores_forbidden_facts(engine):
    good = GoldenItem("t1", "near_duplicate", "What port does HelixDB 3.x listen on by default?",
                      ["helixdb/helix3-install"], ["7410"], ["7400"])
    rec = evaluate_item(engine, good)
    assert rec["correct"] and rec["recall"] == 1.0 and rec["evidence_recall"] == 1.0
    flipped = GoldenItem("t2", "near_duplicate", good.question, ["helixdb/helix3-install"], ["7410"], ["7410"])
    assert not evaluate_item(engine, flipped)["correct"]


def test_eval_results_are_exactly_reproducible(engine):
    items = load_golden()[:40]
    assert run_eval(engine, items)["results_sha256"] == run_eval(engine, items)["results_sha256"]


def test_gate_pass_and_fail_logic():
    base = {k: 0.9 for k in GATED_METRICS}
    assert gate(dict(base), base) == []
    worse = dict(base, answer_correctness=0.85)
    assert gate(worse, base) == ["answer_correctness: 0.8500 < baseline 0.9000"]
    assert gate(worse, base, tolerance=0.06) == []


def test_stored_baseline_matches_current_code(engine):
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    current = baseline_from(run_eval(engine))
    assert gate(current, baseline) == []


def test_cli_gate_passes_on_baseline(capsys):
    assert cli.main(["gate"]) == 0
    assert "GATE PASSED" in capsys.readouterr().out


@pytest.mark.parametrize("override", [["--mode", "vector", "--no-rerank"], ["--refuse-threshold", "0.9"],
                                      ["--chunk-size", "15"]])
def test_cli_gate_fails_on_planted_regression(override, capsys):
    assert cli.main(["gate", *override]) == 1
    assert "GATE FAILED" in capsys.readouterr().out


def test_readme_tables_match_recorded_results():
    from groundtruth.config import ROOT

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert cli.sync_readme(readme) == readme, "README is stale: run `python -m groundtruth sync-readme`"


def test_recorded_scorecard_is_reproduced_by_current_code(engine):
    from groundtruth.evals import RESULTS_DIR

    recorded = json.loads((RESULTS_DIR / "scorecard.json").read_text(encoding="utf-8"))
    assert run_eval(engine)["results_sha256"] == recorded["results_sha256"]
