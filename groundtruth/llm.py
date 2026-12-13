"""Optional LLM generator for any OpenAI-compatible chat endpoint (incl. Gemini).

Never required. Its output is untrusted: sentences are parsed, their [n] markers
are mapped to chunk ids, and everything goes through :func:`answer.enforce`.
Configure with environment variables:

  GROUNDTRUTH_LLM_BASE_URL   e.g. https://api.openai.com/v1
  GROUNDTRUTH_LLM_API_KEY
  GROUNDTRUTH_LLM_MODEL

or set GEMINI_API_KEY to use Gemini's OpenAI-compatible endpoint
(model from GROUNDTRUTH_LLM_MODEL, default gemini-2.5-flash).
"""

from __future__ import annotations

import json
import os
import re
import urllib.request

from .retrieve import Index, Retrieval
from .text import split_sentences

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"
NOT_FOUND = "NOT_IN_DOCUMENTS"
_MARK_RE = re.compile(r"\s*\[(\d+(?:\s*,\s*\d+)*)\]")

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered sources. Every sentence you write must end "
    "with the number(s) of the source(s) that state it, like [1] or [1, 3]. Copy numbers, names "
    "and units exactly. Do not add outside knowledge. If the sources disagree, report both "
    f"claims with their sources. If the sources do not answer the question, reply exactly {NOT_FOUND}."
)


def _post_json(url: str, payload: dict, headers: dict, timeout: float = 30.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - URL comes from operator config
        return json.loads(resp.read().decode())


def parse_cited_sentences(text: str, numbered: list[str]) -> list[tuple[str, list[str]]]:
    """Split model output into sentences and map trailing [n] markers to chunk ids."""
    out: list[tuple[str, list[str]]] = []
    text = text.strip()
    # Attach markers that follow the sentence-final period to the previous sentence.
    text = re.sub(r"([.!?])\s*(\[[\d,\s]+\])", r" \2\1", text)
    for s, e in split_sentences(text):
        sent = text[s:e]
        ids: list[str] = []
        for m in _MARK_RE.finditer(sent):
            for n in m.group(1).split(","):
                k = int(n.strip()) - 1
                ids.append(numbered[k] if 0 <= k < len(numbered) else f"unknown-source-{k + 1}")
        clean = re.sub(r"\s+([.!?,;:])", r"\1", _MARK_RE.sub("", sent)).strip()
        if clean:
            out.append((clean, ids))
    return out


class OpenAICompatibleGenerator:
    name = "llm"

    def __init__(self, base_url: str, api_key: str, model: str, post=_post_json):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self._post = post
        self.name = f"llm:{model}"

    @classmethod
    def from_env(cls) -> "OpenAICompatibleGenerator | None":
        key = os.environ.get("GROUNDTRUTH_LLM_API_KEY")
        base = os.environ.get("GROUNDTRUTH_LLM_BASE_URL")
        model = os.environ.get("GROUNDTRUTH_LLM_MODEL")
        if key and base and model:
            return cls(base, key, model)
        if os.environ.get("GEMINI_API_KEY"):
            return cls(GEMINI_BASE, os.environ["GEMINI_API_KEY"], model or "gemini-2.5-flash")
        return None

    def draft(self, question: str, retrieval: Retrieval, groups, index: Index):
        numbered = [h.chunk.chunk_id for h in retrieval.results]
        sources = "\n\n".join(f"[{i + 1}] ({h.chunk.title}, {h.chunk.date or 'undated'})\n{h.chunk.text}"
                              for i, h in enumerate(retrieval.results))
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Sources:\n\n{sources}\n\nQuestion: {question}"},
            ],
        }
        data = self._post(f"{self.base_url}/chat/completions", payload,
                          {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        content = data["choices"][0]["message"]["content"] or ""
        if content.strip().startswith(NOT_FOUND):
            return None
        return parse_cited_sentences(content, numbered)
