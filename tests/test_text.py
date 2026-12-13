from groundtruth.text import numbers, query_tokens, raw_tokens, split_sentences, stem, tokenize


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("The Server listens on THE port") == ["server", "listen", "port"]


def test_stemmer_folds_common_inflections():
    assert stem("replicas") == stem("replica")
    assert stem("snapshots") == stem("snapshot")
    assert stem("required") == stem("requires") == stem("require")
    assert stem("setting") == "set" and stem("stopped") == "stop"
    assert stem("policies") == "policy"


def test_stemmer_leaves_numbers_and_short_words():
    assert stem("7410") == "7410" and stem("gas") == "gas"


def test_thousands_separator_and_decimals():
    assert raw_tokens("2,150 kg and $2.50") == ["2150", "kg", "and", "2.50"]
    assert numbers("costs $2.75, up from $2.50 in 2024.") == {"2.75", "2.50", "2024"}


def test_question_framing_words_removed_from_queries_only():
    assert query_tokens("How big is the learning budget?") == ["learn", "budget"]
    assert "big" in tokenize("a big budget")


def test_split_sentences_spans_are_exact():
    text = "First one. Second one! Third?"
    spans = split_sentences(text)
    assert [text[s:e] for s, e in spans] == ["First one.", "Second one!", "Third?"]


def test_split_sentences_protects_decimals_and_abbreviations():
    text = "It costs $2.50 today. Ask Dr. Okafor about it. Done."
    assert [text[s:e] for s, e in split_sentences(text)] == [
        "It costs $2.50 today.", "Ask Dr. Okafor about it.", "Done."]


def test_split_sentences_handles_trailing_text_without_period():
    text = "One sentence. Trailing words"
    assert [text[s:e] for s, e in split_sentences(text)] == ["One sentence.", "Trailing words"]
