"""Grounded answering: evidence selection, contradiction surfacing, citation enforcement.

The answer composer only ever emits sentences that a deterministic checker can
trace back to a cited chunk. Generators (extractive or LLM) only *draft*; every
draft goes through the same :func:`enforce` gate before anyone sees it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .config import Settings
from .retrieve import Index, Retrieval
from .text import NEGATIONS, is_number, numbers, raw_tokens, split_sentences, tokenize

REFUSAL_TEXT = "The documents do not contain enough information to answer this question."


@dataclass
class Evidence:
    """One sentence from a retrieved chunk, scored against the question."""
    chunk_id: str
    doc_id: str
    title: str
    date: str
    text: str
    start: int          # character span inside the chunk text
    end: int
    score: float
    chunk_rank: int


@dataclass
class Citation:
    chunk_id: str
    start: int          # span of the best supporting sentence inside the chunk text
    end: int
    support: float


@dataclass
class AnswerSentence:
    text: str
    citations: list[Citation]
    support: float
    supported: bool
    reason: str = ""


@dataclass
class Answer:
    question: str
    refused: bool
    sentences: list[AnswerSentence]
    flagged: list[AnswerSentence]
    contradictions: list[dict]
    confidence: float
    generator: str
    refusal_reason: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        if self.refused:
            return REFUSAL_TEXT
        return " ".join(s.text for s in self.sentences)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["text"] = self.text
        return d


# ---------------------------------------------------------------------------
# Support checking (faithfulness)
# ---------------------------------------------------------------------------

def _weighted_share(terms: list[str], present: set[str], index: Index) -> float:
    total = sum(index.bm25_idf(t) for t in terms)
    if total <= 0:
        return 0.0
    return sum(index.bm25_idf(t) for t in terms if t in present) / total


def check_support(sentence: str, chunk_text: str, index: Index, threshold: float) -> tuple[float, bool, str, tuple[int, int]]:
    """Is ``sentence`` supported by ``chunk_text``?

    Returns (support, supported, reason, best_span). Support is the IDF-weighted
    share of the sentence's content terms found in the best window of one or two
    adjacent chunk sentences. Independently of that score, every number and every
    negation in the claim must literally appear in that window: changing "20" to
    "25" or dropping a "not" can never pass.
    """
    terms = list(dict.fromkeys(tokenize(sentence)))
    if not terms:
        return 0.0, False, "no checkable content", (0, 0)
    spans = split_sentences(chunk_text) or [(0, len(chunk_text))]
    windows = [(s, e) for s, e in spans]
    windows += [(spans[i][0], spans[i + 1][1]) for i in range(len(spans) - 1)]
    claim_nums = numbers(sentence)
    claim_negs = {t for t in raw_tokens(sentence) if t in NEGATIONS}
    best: tuple[float, bool, str, tuple[int, int]] | None = None
    for s, e in windows:
        window = chunk_text[s:e]
        share = _weighted_share(terms, set(tokenize(window)), index)
        missing_nums = sorted(claim_nums - numbers(window))
        win_negs = {t for t in raw_tokens(window) if t in NEGATIONS}
        if missing_nums:
            reason = "number not in source: " + ", ".join(missing_nums)
        elif claim_negs != win_negs:
            reason = "negation differs from source"
        elif share < threshold:
            reason = f"only {share:.0%} of the claim's terms appear in the source"
        else:
            reason = ""
        cand = (share, not reason, reason, (s, e))
        # Prefer supported windows, then higher share, then the shorter (single-sentence) span.
        if best is None or (cand[1], cand[0], s - e) > (best[1], best[0], best[3][0] - best[3][1]):
            best = cand
    return best


def enforce(draft: list[tuple[str, list[str]]], index: Index, settings: Settings) -> tuple[list[AnswerSentence], list[AnswerSentence]]:
    """Verify every drafted sentence against the chunks it cites.

    A sentence is kept only if it cites at least one known chunk and at least one
    cited chunk supports it. Citations that do not support the sentence are
    removed. Everything else is returned as flagged, with the reason.
    """
    kept: list[AnswerSentence] = []
    flagged: list[AnswerSentence] = []
    for text, cited in draft:
        text = text.strip()
        if not text:
            continue
        known = [c for c in dict.fromkeys(cited) if c in index.by_id]
        if not known:
            flagged.append(AnswerSentence(text, [], 0.0, False,
                                          "no citation" if not cited else "cites unknown chunk"))
            continue
        checks = [(cid, check_support(text, index.by_id[cid].text, index, settings.support_threshold))
                  for cid in known]
        cites = [Citation(cid, span[0], span[1], round(sup, 4))
                 for cid, (sup, ok, _, span) in checks if ok]
        if cites:
            kept.append(AnswerSentence(text, cites, max(c.support for c in cites), True))
        else:
            _, (sup, _, why, _) = max(checks, key=lambda x: x[1][0])
            flagged.append(AnswerSentence(text, [], round(sup, 4), False, why))
    return kept, flagged


# ---------------------------------------------------------------------------
# Evidence and contradictions
# ---------------------------------------------------------------------------

def gather_evidence(retrieval: Retrieval, index: Index) -> list[Evidence]:
    """Score every sentence of every retrieved chunk against the question."""
    terms = retrieval.query_terms
    query_nums = {t for t in terms if is_number(t)}
    out: list[Evidence] = []
    seen: dict[str, int] = {}
    for hit in retrieval.results:
        c = hit.chunk
        context = set(tokenize(" ".join([c.title, *c.sections])))
        for s, e in split_sentences(c.text):
            sent = c.text[s:e]
            key = f"{c.doc_id}|{sent}"
            if key in seen:  # same sentence repeated by chunk overlap: keep the better-ranked chunk
                continue
            toks = set(tokenize(sent))
            # A question about "2024" or "version 4" can only be answered by a sentence
            # whose own text or document title mentions that number.
            if query_nums - (toks | set(tokenize(c.title))):
                continue
            score = 0.4 * _weighted_share(terms, toks | context, index) + 0.6 * _weighted_share(terms, toks, index)
            seen[key] = len(out)
            out.append(Evidence(c.chunk_id, c.doc_id, c.title, c.date, sent, s, e, score, hit.rank))
    out.sort(key=lambda ev: (-ev.score, ev.chunk_rank, ev.chunk_id, ev.start))
    return out


def _claim_terms(text: str) -> set[str]:
    return {t for t in tokenize(text) if not is_number(t)}


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def same_claim(a: Evidence, b: Evidence) -> bool:
    """Two sentences state the same kind of fact (wording nearly identical apart from numbers)."""
    return _jaccard(_claim_terms(a.text), _claim_terms(b.text)) >= 0.6


def disambiguates(query_terms: list[str], a: Evidence, b: Evidence) -> Evidence | None:
    """If the question names something only one source's title has (e.g. "3.x", "2023"), return that source."""
    ta, tb = set(tokenize(a.title)), set(tokenize(b.title))
    q = set(query_terms)
    hit_a, hit_b = bool(q & (ta - tb)), bool(q & (tb - ta))
    if hit_a != hit_b:
        return a if hit_a else b
    return None


# ---------------------------------------------------------------------------
# The extractive composer
# ---------------------------------------------------------------------------

def select_evidence(retrieval: Retrieval, index: Index, settings: Settings) -> tuple[list[list[Evidence]], list[dict], list[str]]:
    """Pick answer sentences and surface contradictions.

    Returns (groups, contradictions, notes). Each group is one answer sentence
    and the evidence that states it (several sources = corroboration).
    """
    evidence = [ev for ev in gather_evidence(retrieval, index) if ev.score >= settings.sentence_threshold]
    notes: list[str] = []
    if not evidence:
        return [], [], notes
    top = evidence[0].score
    groups: list[list[Evidence]] = []
    contradictions: list[dict] = []
    excluded: set[int] = set()
    q = retrieval.query_terms
    for i, ev in enumerate(evidence):
        if i in excluded:
            continue
        absorbed = False
        for group in groups:
            lead = group[0]
            if lead.doc_id == ev.doc_id or not same_claim(lead, ev):
                continue
            if numbers(lead.text) == numbers(ev.text):
                group.append(ev)  # corroborating near-duplicate from another document
                absorbed = True
                break
            winner = disambiguates(q, lead, ev)
            if winner is lead:
                notes.append(f"Ignored {ev.chunk_id}: the question refers to '{lead.title}', not '{ev.title}'.")
                absorbed = True
                break
            if winner is ev:
                notes.append(f"Ignored {lead.chunk_id}: the question refers to '{ev.title}', not '{lead.title}'.")
                group[:] = [ev]
                absorbed = True
                break
            claims = sorted([lead, ev], key=lambda x: (x.date, x.chunk_id), reverse=True)
            contradictions.append({
                "claims": [{"text": c.text, "chunk_id": c.chunk_id, "doc_id": c.doc_id,
                            "title": c.title, "date": c.date} for c in claims],
                "newest_chunk_id": claims[0].chunk_id if claims[0].date != claims[1].date else None,
            })
            groups.append([ev])
            absorbed = True
            break
        if absorbed:
            continue
        if len(groups) >= settings.max_sentences or ev.score < 0.75 * top:
            continue
        groups.append([ev])
    # Order: conflicting claims stay adjacent (newest first); otherwise by score.
    return groups, contradictions, notes


class ExtractiveGenerator:
    """Default, key-free generator: answer sentences are copied verbatim from chunks."""

    name = "extractive"

    def draft(self, question: str, retrieval: Retrieval, groups: list[list[Evidence]], index: Index) -> list[tuple[str, list[str]]]:
        return [(g[0].text, [ev.chunk_id for ev in g]) for g in groups]


def compose(question: str, retrieval: Retrieval, index: Index, settings: Settings, generator=None) -> Answer:
    gen = generator or ExtractiveGenerator()
    groups, contradictions, notes = select_evidence(retrieval, index, settings)
    if retrieval.confidence < settings.refuse_threshold:
        return Answer(question, True, [], [], [], retrieval.confidence, gen.name,
                      f"Retrieval confidence {retrieval.confidence:.2f} is below the refusal threshold "
                      f"{settings.refuse_threshold:.2f}: the best passage covers too little of the question.", notes)
    if not groups:
        return Answer(question, True, [], [], [], retrieval.confidence, gen.name,
                      "No retrieved sentence is relevant enough to the question.", notes)
    draft = gen.draft(question, retrieval, groups, index)
    if draft is None:  # generator declared the question unanswerable
        return Answer(question, True, [], [], contradictions, retrieval.confidence, gen.name,
                      f"The {gen.name} generator found no answer in the retrieved passages.", notes)
    kept, flagged = enforce(draft, index, settings)
    if not kept:
        return Answer(question, True, [], flagged, contradictions, retrieval.confidence, gen.name,
                      "Every drafted sentence failed citation verification.", notes)
    return Answer(question, False, kept, flagged, contradictions, retrieval.confidence, gen.name, "", notes)
