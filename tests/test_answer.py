import pytest

from groundtruth.answer import REFUSAL_TEXT, check_support, compose, enforce
from groundtruth.llm import OpenAICompatibleGenerator, parse_cited_sentences

PTO = "northwind/pto-policy-2025#0"


def _pto_text(engine):
    return engine.index.by_id[PTO].text


def test_verbatim_sentence_is_supported(engine):
    sent = "Full-time employees at Northwind Robotics receive 25 days of paid time off per calendar year."
    support, ok, reason, (s, e) = check_support(sent, _pto_text(engine), engine.index, 0.8)
    assert ok and support == pytest.approx(1.0) and _pto_text(engine)[s:e] == sent


def test_planted_changed_number_is_flagged(engine):
    kept, flagged = enforce([("Full-time employees at Northwind Robotics receive 30 days of paid time off.", [PTO])],
                            engine.index, engine.settings)
    assert not kept and flagged[0].reason == "number not in source: 30"


def test_planted_negation_flip_is_flagged(engine):
    cid = "northwind/passwords-and-mfa#1"
    text = engine.index.by_id[cid].text
    assert "SMS codes are not allowed" in text
    kept, flagged = enforce([("SMS codes are allowed as a second factor.", [cid])], engine.index, engine.settings)
    assert not kept and flagged[0].reason == "negation differs from source"


def test_planted_hallucinated_claim_is_flagged(engine):
    kept, flagged = enforce([("Employees also receive unlimited parental leave and a yearly bonus.", [PTO])],
                            engine.index, engine.settings)
    assert not kept and "appear in the source" in flagged[0].reason


def test_uncited_and_unknown_citations_are_flagged(engine):
    kept, flagged = enforce([("Full-time employees receive 25 days of paid time off.", []),
                             ("Full-time employees receive 25 days of paid time off.", ["nope#9"])],
                            engine.index, engine.settings)
    assert not kept and [f.reason for f in flagged] == ["no citation", "cites unknown chunk"]


def test_wrong_citation_removed_when_another_supports(engine):
    wrong = "aurora/budget#0"
    kept, _ = enforce([("Full-time employees at Northwind Robotics receive 25 days of paid time off per calendar year.",
                        [wrong, PTO])], engine.index, engine.settings)
    assert [c.chunk_id for c in kept[0].citations] == [PTO]


def test_every_answer_sentence_is_cited_and_verified(engine):
    answer, _, _ = engine.ask("How many voting replicas can a HelixDB 3.x cluster have?")
    assert not answer.refused and answer.sentences
    for s in answer.sentences:
        assert s.supported and s.citations
        for c in s.citations:
            assert engine.index.by_id[c.chunk_id].text[c.start:c.end] == s.text  # exact supporting span
    assert "7 voting replicas" in answer.text


def test_must_refuse_question_is_refused(engine):
    answer, _, _ = engine.ask("What is Northwind's parental leave policy?")
    assert answer.refused and answer.text == REFUSAL_TEXT and "below the refusal threshold" in answer.refusal_reason


def test_refusal_threshold_behaviour(engine):
    q = "How many voting replicas can a HelixDB 3.x cluster have?"
    retrieval = engine.retrieve(q)
    at = engine.settings.replace(refuse_threshold=retrieval.confidence)
    above = engine.settings.replace(refuse_threshold=min(1.0, retrieval.confidence + 1e-6) + 0.01)
    assert not compose(q, retrieval, engine.index, at).refused
    assert compose(q, retrieval, engine.index, above).refused


def test_contradiction_surfaced_not_merged(engine):
    answer, _, _ = engine.ask("How thick is Tethra's ice shell?")
    assert not answer.refused and len(answer.contradictions) == 1
    c = answer.contradictions[0]
    assert {x["doc_id"] for x in c["claims"]} == {"aurora/ice-shell-2029", "aurora/ice-shell-2030"}
    assert c["newest_chunk_id"].startswith("aurora/ice-shell-2030")
    assert "18 km" in answer.text and "24 km" in answer.text


def test_version_in_question_disambiguates_near_duplicates(engine):
    answer, _, _ = engine.ask("What port does HelixDB 3.x listen on by default?")
    assert "7410" in answer.text and "7400" not in answer.text and not answer.contradictions
    # No number in the question: the word "preliminary" only matches one source's title.
    answer, _, _ = engine.ask("What was the preliminary estimate of Tethra's ice shell thickness?")
    assert "18 km" in answer.text and "24 km" not in answer.text and not answer.contradictions
    assert any("ice-shell-2030" in n and "Preliminary" in n for n in answer.notes)


def test_number_in_question_must_be_in_sentence_or_title(engine):
    answer, _, _ = engine.ask("What did a transit day pass cost in 2024?")
    assert "$7" in answer.text and "$8" not in answer.text


def test_identical_claims_from_two_documents_corroborate(engine):
    answer, _, _ = engine.ask("How much is a monthly transit pass?")
    docs = {engine.index.by_id[c.chunk_id].doc_id for c in answer.sentences[0].citations}
    assert docs == {"avalon/transit-fares-2024", "avalon/transit-fares-2025"} and not answer.contradictions


def test_similar_but_different_facts_are_not_a_contradiction(engine):
    # "A day pass costs $8." vs "A monthly pass costs $95." share words but are different facts.
    answer, _, _ = engine.ask("What does a monthly transit pass cost?")
    assert "$95" in answer.text and not answer.contradictions


def test_answers_are_deterministic(engine):
    q = "How much does a single bus ride cost in Port Avalon?"
    assert engine.ask(q)[0].to_dict() == engine.ask(q)[0].to_dict()


def test_parse_cited_sentences_maps_markers():
    out = parse_cited_sentences("The port is 7410 [1]. It needs 8 GB [1, 2]. Uncited claim.", ["a#0", "b#0"])
    assert out == [("The port is 7410.", ["a#0"]), ("It needs 8 GB.", ["a#0", "b#0"]), ("Uncited claim.", [])]
    assert parse_cited_sentences("Bad ref [7].", ["a#0"]) == [("Bad ref.", ["unknown-source-7"])]


def _fake_llm(content):
    calls = []

    def post(url, payload, headers):
        calls.append((url, payload, headers))
        return {"choices": [{"message": {"content": content}}]}

    return OpenAICompatibleGenerator("https://llm.example/v1", "k", "fake", post=post), calls


def test_llm_output_goes_through_citation_enforcement(engine):
    q = "How many voting replicas can a HelixDB 3.x cluster have?"
    retrieval = engine.retrieve(q)
    n = next(i for i, h in enumerate(retrieval.results, 1) if "7 voting replicas" in h.chunk.text)
    gen, calls = _fake_llm(f"A cluster supports at most 7 voting replicas [{n}]. "
                           f"Each replica also gets a free GPU cluster [{n}]. Clusters are fast.")
    answer = compose(q, retrieval, engine.index, engine.settings, gen)
    assert [s.text for s in answer.sentences] == ["A cluster supports at most 7 voting replicas."]
    assert [f.reason for f in answer.flagged][1] == "no citation"
    assert len(answer.flagged) == 2 and answer.generator == "llm:fake"
    assert calls[0][0] == "https://llm.example/v1/chat/completions" and calls[0][1]["temperature"] == 0


def test_llm_not_in_documents_becomes_refusal(engine):
    q = "How many voting replicas can a HelixDB 3.x cluster have?"
    gen, _ = _fake_llm("NOT_IN_DOCUMENTS")
    answer = compose(q, engine.retrieve(q), engine.index, engine.settings, gen)
    assert answer.refused and "found no answer" in answer.refusal_reason


def test_llm_fully_hallucinated_answer_is_refused(engine):
    q = "How many voting replicas can a HelixDB 3.x cluster have?"
    gen, _ = _fake_llm("HelixDB supports 99 voting replicas [1].")
    answer = compose(q, engine.retrieve(q), engine.index, engine.settings, gen)
    assert answer.refused and answer.flagged[0].reason.startswith("number not in source")


def test_llm_from_env(monkeypatch):
    for k in ("GROUNDTRUTH_LLM_API_KEY", "GROUNDTRUTH_LLM_BASE_URL", "GROUNDTRUTH_LLM_MODEL", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert OpenAICompatibleGenerator.from_env() is None
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    gen = OpenAICompatibleGenerator.from_env()
    assert gen.base_url.startswith("https://generativelanguage.googleapis.com") and gen.model == "gemini-2.5-flash"
