"""Deterministic text utilities: tokenisation, light stemming, sentence splitting.

Everything here is pure and order-stable so the whole pipeline is reproducible.
"""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been
    before being below between both but by can could did do does doing down during
    each few for from further had has have having he her here hers herself him
    himself his how i if in into is it its itself just me more most my myself no
    nor not of off on once only or other our ours ourselves out over own same she
    should so some such than that the their theirs them themselves then there these
    they this those through to too under until up very was we were what when where
    which while who whom why will with would you your yours yourself yourselves
    does many much get gets got also may might must shall per s t
    """.split()
)

# Interrogative framing words ("how big", "how often", "what happens") describe the
# *type* of answer wanted, not the topic, so they are dropped from questions only.
QUESTION_WORDS = frozenset(
    "big large long often soon quickly happen happens kind type exactly".split()
)

# Words that carry polarity. Kept as tokens (not stopwords) so "not" survives
# for contradiction checks, but excluded from retrieval scoring via STOPWORDS.
NEGATIONS = frozenset({"no", "not", "never", "none", "cannot", "without"})

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
_NUMBER_RE = re.compile(r"^[0-9][0-9.,]*$")


def stem(word: str) -> str:
    """A tiny, predictable suffix stripper (not Porter; documented as such).

    It only folds the most common English inflections so that
    "replicas"/"replica" and "snapshots"/"snapshot" match.
    """
    if _NUMBER_RE.match(word) or len(word) <= 3:
        return word
    return _strip_e(_strip_suffix(word))


def _strip_suffix(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("sses"):
        return word[:-2]
    if word.endswith("ing") and len(word) > 5:
        return _undouble(word[:-3])
    if word.endswith("ed") and len(word) > 4 and not word.endswith("eed"):
        return _undouble(word[:-2])
    if word.endswith(("xes", "zes", "ches", "shes")) and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _undouble(word: str) -> str:
    # "setting" -> "sett" -> "set", "stopped" -> "stopp" -> "stop" (but keep "ll", "ss", "zz").
    if len(word) >= 4 and word[-1] == word[-2] and word[-1] not in "aeiouylsz":
        return word[:-1]
    return word


def _strip_e(word: str) -> str:
    # "require"/"required"/"requires" all fold to "requir".
    if len(word) >= 4 and word.endswith("e") and not word.endswith("ee"):
        return word[:-1]
    return word


def raw_tokens(text: str) -> list[str]:
    """Lower-cased word tokens. Thousands separators are removed ("2,150" -> "2150")."""
    out = []
    for tok in _TOKEN_RE.findall(text.lower()):
        if "," in tok:
            tok = tok.replace(",", "")
        out.append(tok.rstrip("."))
    return out


def tokenize(text: str) -> list[str]:
    """Content tokens used for scoring: stopwords removed, light stemming applied."""
    return [stem(t) for t in raw_tokens(text) if t not in STOPWORDS]


def query_tokens(question: str) -> list[str]:
    """Content tokens of a question: like :func:`tokenize`, minus interrogative framing words."""
    return [stem(t) for t in raw_tokens(question) if t not in STOPWORDS and t not in QUESTION_WORDS]


def is_number(token: str) -> bool:
    return bool(_NUMBER_RE.match(token))


def numbers(text: str) -> set[str]:
    return {t for t in raw_tokens(text) if is_number(t)}


_ABBREV = ("dr.", "mr.", "ms.", "mrs.", "e.g.", "i.e.", "vs.", "etc.", "no.")


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Return (start, end) character spans of sentences in ``text``.

    Splits on . ! ? followed by whitespace and an upper-case letter, digit, or
    quote, while protecting common abbreviations and decimals like 2.50.
    Spans exclude surrounding whitespace so they can be highlighted exactly.
    """
    spans: list[tuple[int, int]] = []
    start = 0
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in ".!?":
            j = i + 1
            if j >= n or text[j].isspace():
                k = j
                while k < n and text[k].isspace():
                    k += 1
                word_start = text.rfind(" ", start, i) + 1
                word = text[word_start : i + 1].lower()
                protected = word in _ABBREV
                if not protected and (k >= n or text[k].isupper() or text[k].isdigit() or text[k] in "\"'("):
                    spans.append((start, j))
                    start = k
                    i = k
                    continue
        i += 1
    if start < n and text[start:].strip():
        end = n
        while end > start and text[end - 1].isspace():
            end -= 1
        spans.append((start, end))
    # Trim leading whitespace of each span.
    cleaned = []
    for s, e in spans:
        while s < e and text[s].isspace():
            s += 1
        if s < e:
            cleaned.append((s, e))
    return cleaned
