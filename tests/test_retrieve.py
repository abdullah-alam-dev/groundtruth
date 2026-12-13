import math

import pytest

from groundtruth.config import DEFAULT_RERANK_WEIGHTS, Settings
from groundtruth.retrieve import Index
from tests.conftest import make_chunk

# Hand-checked tiny corpus: a="cat dog", b="cat cat fish", c="dog bird"
# N=3, avgdl=7/3, df(cat)=2, k1=1.5, b=0.75


def test_bm25_idf_hand_checked(tiny_index):
    assert tiny_index.bm25_idf("cat") == pytest.approx(math.log(1 + 1.5 / 2.5))      # ln 1.6
    assert tiny_index.bm25_idf("fish") == pytest.approx(math.log(1 + 2.5 / 1.5))
    assert tiny_index.bm25_idf("zebra") == pytest.approx(math.log(1 + 3.5 / 0.5))     # unknown term = max idf


def test_bm25_scores_hand_checked(tiny_index):
    s = tiny_index.bm25_scores(["cat"])
    idf = math.log(1.6)
    a = idf * 1 * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 2 / (7 / 3)))
    b = idf * 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * 3 / (7 / 3)))
    assert s[0] == pytest.approx(a) and s[1] == pytest.approx(b)
    assert 2 not in s and s[1] > s[0]


def test_bm25_length_normalisation_prefers_shorter_doc():
    idx = Index([make_chunk("s#0", "cat"), make_chunk("l#0", "cat fish bird dog cow")], Settings())
    s = idx.bm25_scores(["cat"])
    assert s[0] > s[1]


def test_tfidf_vectors_are_unit_length_and_cosine_hand_checked(tiny_index):
    for vec in tiny_index.vectors:
        assert math.sqrt(sum(v * v for v in vec.values())) == pytest.approx(1.0)
    idf = {t: math.log(4 / (1 + df)) + 1 for t, df in {"cat": 2, "dog": 2, "fish": 1}.items()}
    w_cat, w_fish = (1 + math.log(2)) * idf["cat"], idf["fish"]
    expected = w_cat / math.sqrt(w_cat ** 2 + w_fish ** 2)  # query "cat" vs chunk b
    assert tiny_index.vector_scores(["cat"])[1] == pytest.approx(expected)


def test_identical_text_gives_cosine_one():
    idx = Index([make_chunk("x#0", "red fox jumps"), make_chunk("y#0", "blue whale")], Settings())
    assert idx.vector_scores(["red", "fox", "jump"])[0] == pytest.approx(1.0)


def test_rrf_fusion_values_and_ranks(engine):
    r = engine.retrieve("Which command creates a HelixDB snapshot?")
    top = r.fused[0]
    expected = sum(1 / (60 + rank) for rank in (top["bm25_rank"], top["vector_rank"]) if rank)
    assert top["rrf"] == pytest.approx(expected)
    assert [f["rank"] for f in r.fused] == list(range(1, len(r.fused) + 1))
    assert all(r.fused[i]["rrf"] >= r.fused[i + 1]["rrf"] for i in range(len(r.fused) - 1))


def test_single_mode_uses_only_that_retriever(engine):
    r = engine.retrieve("default port", engine.settings.replace(mode="bm25"))
    assert all(f["vector_rank"] is None for f in r.fused)
    with pytest.raises(ValueError):
        engine.retrieve("x", engine.settings.replace(mode="dense"))


def test_reranker_score_is_weighted_sum_of_bounded_features(engine):
    r = engine.retrieve("What port does HelixDB 3.x listen on by default?")
    assert sum(DEFAULT_RERANK_WEIGHTS.values()) == pytest.approx(1.0)
    for item in r.reranked:
        assert all(0.0 <= v <= 1.0 for v in item["features"].values())
        assert item["score"] == pytest.approx(sum(DEFAULT_RERANK_WEIGHTS[k] * v for k, v in item["features"].items()))
    scores = [x["score"] for x in r.reranked]
    assert scores == sorted(scores, reverse=True)


def test_reranker_promotes_title_match_for_versioned_question(engine):
    r = engine.retrieve("What port does HelixDB 3.x listen on by default?")
    assert r.results[0].chunk.doc_id == "helixdb/helix3-install"
    r2 = engine.retrieve("What is the default port of HelixDB 2.x?")
    assert r2.results[0].chunk.doc_id == "helixdb/helix2-install"


def test_reranker_off_returns_fusion_order(engine):
    s = engine.settings.replace(rerank=False)
    r = engine.retrieve("How thick is Tethra's ice shell?", s)
    assert r.reranked == []
    assert [h.chunk.chunk_id for h in r.results] == [f["chunk_id"] for f in r.fused[: s.top_k]]


def test_recency_feature_orders_by_document_date(engine):
    r = engine.retrieve("How thick is Tethra's ice shell?")
    rec = {x["chunk_id"].split("#")[0]: x["features"]["recency"] for x in r.reranked}
    assert rec["aurora/ice-shell-2030"] > rec["aurora/ice-shell-2029"]


def test_coverage_penalises_unknown_terms(engine):
    known = engine.retrieve("How many voting replicas can a HelixDB 3.x cluster have?")
    unknown = engine.retrieve("What is the parental leave policy?")
    assert known.confidence == pytest.approx(1.0)
    assert unknown.confidence < engine.settings.refuse_threshold


def test_retrieval_is_deterministic_and_ties_break_by_id():
    idx = Index([make_chunk("b#0", "same words here"), make_chunk("a#0", "same words here")], Settings())
    r1, r2 = idx.search("same words"), idx.search("same words")
    assert [h.chunk.chunk_id for h in r1.bm25] == ["a#0", "b#0"]
    assert [(h.chunk.chunk_id, h.score) for h in r1.results] == [(h.chunk.chunk_id, h.score) for h in r2.results]


def test_query_with_no_known_terms_returns_nothing(engine):
    r = engine.retrieve("Xylophone quokka?")
    assert r.results == [] and r.confidence == 0.0
