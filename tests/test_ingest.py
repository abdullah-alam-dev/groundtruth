import pytest

from groundtruth.config import CORPUS_DIR, Settings
from groundtruth.ingest import (build_chunks, chunk_document, fingerprint, load_documents,
                                parse_document)
from groundtruth.text import split_sentences

DOC = """---
title: Test Doc
date: 2024-01-02
---
## Alpha
One two three four five. Six seven eight.

## Beta
Nine ten eleven twelve. Thirteen fourteen.
"""


def test_parse_front_matter_and_sections():
    d = parse_document(DOC, "x/test")
    assert d.title == "Test Doc" and d.date == "2024-01-02"
    assert [h for h, _ in d.sections] == ["Alpha", "Beta"]
    assert d.sections[0][1] == "One two three four five. Six seven eight."


def test_parse_without_front_matter_uses_h1_or_filename():
    assert parse_document("# Heading One\nBody text.", "a/b").title == "Heading One"
    assert parse_document("Just text.", "a/my-notes_v2").title == "My Notes V2"
    assert parse_document("---\ndate: soon\n---\nx.", "a/b").date == ""


def test_chunks_never_split_sentences():
    d = parse_document(DOC, "x/test")
    for size in (1, 3, 5, 9, 100):
        for c in chunk_document(d, size, 0):
            for s, e in split_sentences(c.text):
                assert c.text[s:e] in {"One two three four five.", "Six seven eight.",
                                       "Nine ten eleven twelve.", "Thirteen fourteen."}


def test_chunk_size_boundary_and_sections_metadata():
    d = parse_document(DOC, "x/test")
    chunks = chunk_document(d, 8, 0)  # 5+3 words fit exactly; the next sentence would overflow
    assert [c.text for c in chunks] == ["One two three four five. Six seven eight.",
                                        "Nine ten eleven twelve. Thirteen fourteen."]
    assert chunks[0].sections == ("Alpha",) and chunks[1].sections == ("Beta",)
    assert [c.chunk_id for c in chunks] == ["x/test#0", "x/test#1"]


def test_oversized_sentence_still_forms_a_chunk():
    d = parse_document("A very long sentence with many many words in it.", "x/long")
    chunks = chunk_document(d, 3, 0)
    assert len(chunks) == 1 and chunks[0].text.startswith("A very long")


def test_overlap_repeats_trailing_sentence_and_always_advances():
    d = parse_document(DOC, "x/test")
    chunks = chunk_document(d, 9, 3)
    assert chunks[0].text.endswith("Six seven eight.")
    assert chunks[1].text.startswith("Six seven eight.")
    assert len(chunks) < 10  # terminates
    with pytest.raises(ValueError):
        chunk_document(d, 0, 0)


def test_builtin_corpus_loads_deterministically():
    docs = load_documents(Settings())
    assert len(docs) == 61
    assert [d.doc_id for d in docs] == sorted(d.doc_id for d in docs)
    assert all(d.title and d.date for d in docs)


def test_extra_docs_are_namespaced_and_missing_paths_fail(tmp_path):
    (tmp_path / "note.txt").write_text("Zebra crossings are painted yearly.", encoding="utf-8")
    docs = load_documents(Settings(extra_docs=(str(tmp_path),)))
    assert "user/note" in {d.doc_id for d in docs}
    with pytest.raises(FileNotFoundError):
        load_documents(Settings(extra_docs=(str(tmp_path / "nope"),)))


def test_index_cache_roundtrip_and_fingerprint(tmp_path):
    s = Settings()
    fresh, fp, cached = build_chunks(s, CORPUS_DIR, tmp_path)
    again, fp2, cached2 = build_chunks(s, CORPUS_DIR, tmp_path)
    assert not cached and cached2 and fp == fp2 and fresh == again
    docs = load_documents(s)
    assert fingerprint(docs, s) != fingerprint(docs, s.replace(chunk_size=41))
