"""Document loading, sentence-aligned chunking, and the on-disk index cache.

Documents are Markdown/plain-text files. An optional front-matter block sets
``title`` and ``date``; ``## Heading`` lines start sections. Chunks are windows of
whole sentences (never cut mid-sentence), so every citation points at text a
reader can verify.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import CORPUS_DIR, INDEX_DIR, Settings
from .text import split_sentences

INDEX_VERSION = 3
_FRONT_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    date: str
    sections: tuple  # tuple[(heading, text)]
    source: str      # "builtin" or "user"


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    date: str
    sections: tuple  # headings covered by this chunk, in order
    text: str        # the exact chunk text shown to users and checked by citations
    position: int    # chunk index within its document

    @property
    def context(self) -> str:
        """Title + headings + text: what the retrievers index (contextual chunk header)."""
        return " ".join([self.title, *self.sections, self.text])


def parse_document(raw: str, doc_id: str, source: str = "builtin") -> Document:
    raw = raw.replace("\r\n", "\n")
    meta: dict[str, str] = {}
    m = _FRONT_RE.match(raw)
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip().lower()] = v.strip()
        raw = raw[m.end():]
    title = meta.get("title", "")
    sections: list[tuple[str, list[str]]] = []
    heading = ""
    buf: list[str] = []
    for line in raw.split("\n"):
        stripped = line.strip()
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            text = stripped[level:].strip()
            if level == 1 and not title:
                title = text
                continue
            if buf and " ".join(buf).strip():
                sections.append((heading, buf))
            heading, buf = text, []
        elif stripped:
            buf.append(stripped)
        else:
            buf.append("")
    if buf and " ".join(buf).strip():
        sections.append((heading, buf))
    # Paragraph lines are joined with single spaces.
    norm = tuple(
        (h, re.sub(r"\s+", " ", " ".join(lines)).strip()) for h, lines in sections
    )
    if not title:
        title = doc_id.rsplit("/", 1)[-1].replace("-", " ").replace("_", " ").title()
    date = meta.get("date", "")
    if not _DATE_RE.match(date):
        date = ""
    return Document(doc_id=doc_id, title=title, date=date, sections=norm, source=source)


def _iter_files(path: Path):
    if path.is_file():
        yield path.parent, path
    elif path.is_dir():
        for p in sorted(path.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".md", ".txt"):
                yield path, p


def load_documents(settings: Settings, corpus_dir: Path = CORPUS_DIR) -> list[Document]:
    """Load the built-in corpus plus any extra user folders/files, sorted by doc id."""
    docs: dict[str, Document] = {}
    sources = [(Path(corpus_dir), "builtin")] + [(Path(p), "user") for p in settings.extra_docs]
    for base, source in sources:
        if not base.exists():
            raise FileNotFoundError(f"document path not found: {base}")
        for root, f in _iter_files(base):
            rel = f.relative_to(root).with_suffix("").as_posix()
            doc_id = rel if source == "builtin" else f"user/{rel}"
            if doc_id in docs:
                raise ValueError(f"duplicate document id: {doc_id}")
            docs[doc_id] = parse_document(f.read_text(encoding="utf-8"), doc_id, source)
    return [docs[k] for k in sorted(docs)]


def chunk_document(doc: Document, size: int, overlap: int) -> list[Chunk]:
    """Greedy sentence-aligned windows of about ``size`` words.

    A window always holds at least one sentence. The next window starts so that
    the last sentences of the previous one (up to ``overlap`` words) are repeated,
    and always advances by at least one sentence.
    """
    if size < 1 or overlap < 0:
        raise ValueError("chunk size must be >= 1 and overlap >= 0")
    sents: list[tuple[str, str]] = []
    for heading, text in doc.sections:
        for s, e in split_sentences(text):
            sents.append((heading, text[s:e]))
    chunks: list[Chunk] = []
    start = 0
    n = len(sents)
    while start < n:
        end = start
        words = 0
        while end < n:
            w = len(sents[end][1].split())
            if end > start and words + w > size:
                break
            words += w
            end += 1
        headings: list[str] = []
        for h, _ in sents[start:end]:
            if h and h not in headings:
                headings.append(h)
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}#{len(chunks)}",
                doc_id=doc.doc_id,
                title=doc.title,
                date=doc.date,
                sections=tuple(headings),
                text=" ".join(s for _, s in sents[start:end]),
                position=len(chunks),
            )
        )
        if end >= n:
            break
        nxt = end
        back = 0
        while nxt - 1 > start and back + len(sents[nxt - 1][1].split()) <= overlap:
            nxt -= 1
            back += len(sents[nxt][1].split())
        start = max(nxt, start + 1)
    return chunks


def fingerprint(docs: list[Document], settings: Settings) -> str:
    h = hashlib.sha256()
    h.update(f"v{INDEX_VERSION}|{settings.chunk_size}|{settings.chunk_overlap}".encode())
    for d in docs:
        h.update(json.dumps(asdict(d), sort_keys=True).encode())
    return h.hexdigest()[:16]


def build_chunks(settings: Settings, corpus_dir: Path = CORPUS_DIR,
                 index_dir: Path | None = INDEX_DIR) -> tuple[list[Chunk], str, bool]:
    """Return (chunks, fingerprint, loaded_from_cache).

    Chunks are cached as JSON keyed by a content fingerprint, so a cache can never
    serve chunks for a different corpus or chunking config.
    """
    docs = load_documents(settings, corpus_dir)
    fp = fingerprint(docs, settings)
    path = Path(index_dir) / f"chunks-{fp}.json" if index_dir else None
    if path and path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        chunks = [Chunk(**{**c, "sections": tuple(c["sections"])}) for c in data["chunks"]]
        return chunks, fp, True
    chunks = [c for d in docs for c in chunk_document(d, settings.chunk_size, settings.chunk_overlap)]
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"fingerprint": fp, "settings": {"chunk_size": settings.chunk_size,
                   "chunk_overlap": settings.chunk_overlap},
                   "chunks": [asdict(c) for c in chunks]}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
        tmp.replace(path)
    return chunks, fp, False
