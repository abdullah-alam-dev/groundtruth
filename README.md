<div align="center">

# 🔎 GroundTruth

### RAG that proves every sentence.

<a href="https://abdullah-alam-dev.github.io/groundtruth/"><img src="docs/hero.svg" width="100%" alt="GroundTruth — RAG that proves every sentence. Q: What is the default port of HelixDB 3.x? A: After installation the server listens on port 7410 by default. [helixdb/helix3-install#0] — terms, numbers and negations verified against the cited span."></a>

<br/>

<a href="https://github.com/abdullah-alam-dev/groundtruth/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/abdullah-alam-dev/groundtruth/ci.yml?branch=master&style=for-the-badge&label=CI&labelColor=0a101d&logo=githubactions&logoColor=5eead4"></a>
<a href="tests/"><img alt="tests: 90 passing" src="https://img.shields.io/badge/tests-90%20passing-2ea44f?style=for-the-badge&labelColor=0a101d"></a>
<a href="https://www.python.org/"><img alt="Python 3.11 | 3.14" src="https://img.shields.io/badge/python-3.11%20%7C%203.14-38bdf8?style=for-the-badge&labelColor=0a101d&logo=python&logoColor=38bdf8"></a>
<a href="https://fastapi.tiangolo.com/"><img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-server-5eead4?style=for-the-badge&labelColor=0a101d&logo=fastapi&logoColor=5eead4"></a>
<a href="#-quickstart"><img alt="no API key" src="https://img.shields.io/badge/API%20key-not%20needed-a78bfa?style=for-the-badge&labelColor=0a101d"></a>
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-94a3b8?style=for-the-badge&labelColor=0a101d"></a>

<br/><br/>

<a href="https://abdullah-alam-dev.github.io/groundtruth/"><img src="docs/live-button.svg" width="400" alt="▶ Try it live in your browser"></a>

<sub>The real Python engine runs <b>inside your browser</b> via Pyodide: no server, no API key, nothing to install.</sub>

<br/><br/>

<img src="docs/stats.svg" width="100%" alt="175 golden questions · faithfulness 1.000 · citation coverage 1.000 · doc recall@5 0.980 · 90 tests passing">

| 🎯 Golden questions | 🧾 Faithfulness | 📌 Citation coverage | 🔍 Doc recall@5 | ✅ Tests |
|:---:|:---:|:---:|:---:|:---:|
| **175** | **1.000** | **1.000** | **0.980** | **90 passing** |

<sub>Answer correctness **0.789** · paraphrased questions **0.314** (disclosed TF-IDF limit) · reranker lifts recall@1 **0.927 → 0.954** · CI gate blocks regressions · no API key, ever.</sub>

<br/>

<b>
<a href="#-your-first-60-seconds">First 60 seconds</a> ·
<a href="#-how-it-works">How it works</a> ·
<a href="#-the-proof">The proof</a> ·
<a href="#-quickstart">Quickstart</a> ·
<a href="#-cli">CLI</a> ·
<a href="#-add-your-own-documents">Your documents</a> ·
<a href="#-architecture">Architecture</a> ·
<a href="#-limitations">Limitations</a> ·
<a href="#-roadmap">Roadmap</a>
</b>

</div>

<br/>

<p align="center"><b>Most RAG demos <i>hope</i> the model stays on the documents. GroundTruth <i>checks</i> every sentence against the exact span it cites.</b></p>

<table>
<tr>
<td width="25%" valign="top">

### 🔗 Cited

Every sentence carries a citation to a chunk. No citation means the sentence is not shown.

</td>
<td width="25%" valign="top">

### ✅ Checked

Content terms, **numbers** and **negations** must match the cited span, or the sentence is flagged and dropped.

</td>
<td width="25%" valign="top">

### ⚖️ Honest about conflicts

When two sources disagree, both claims are shown with their dates, newest first. Nothing is merged.

</td>
<td width="25%" valign="top">

### 🛑 Refuses

When retrieval can't cover the question, the answer is *"not in the documents"*. It never guesses.

</td>
</tr>
</table>

<p align="center">
<img src="docs/readme/citation-beams.svg" width="100%" alt="Animated diagram: RAG that proves every sentence — each answer sentence connects by a glowing citation beam to its exact source chunk while a proof scan checks terms, numbers and negations and checkmarks appear">
</p>

<p align="center">
<img src="docs/demo.gif" width="100%" alt="Recording of the live demo: a question answered with ranked chunks and cited sentences, a citation click highlighting the exact supporting span, an unanswerable question refused, and two conflicting sources shown side by side with their dates"><br/>
<sub><i>Recorded from the live site, not a mockup: an answer, a citation highlight, a refusal, and a contradiction surfaced.</i></sub>
</p>

<img src="docs/divider.svg" width="100%" alt="">

## ✨ Your first 60 seconds

Open the **[live demo](https://abdullah-alam-dev.github.io/groundtruth/)**, or run it locally with the [Quickstart](#-quickstart).

| | Do this | What you'll see |
|:---:|---|---|
| **1** | Ask *What is the default port of HelixDB 3.x?* | A cited answer. It picks the **3.x** document (port 7410), not its 2.x sibling (port 7400). |
| **2** | Watch the left panel | The top chunks with per-stage scores. Tabs show each ranking (**Reranked · RRF fusion · BM25 · TF-IDF vector**), and bars show each reranker feature's contribution. |
| **3** | Click a citation | The source chunk opens with the **exact supporting span highlighted**. |
| **4** | Ask *What is Northwind's parental leave policy?* | **Not in the documents**, with the reason: confidence 0.41 is below the 0.55 threshold. Then try *How thick is Tethra's ice shell?* Two reports disagree (18 km in 2029, 24 km in 2030), and **both are shown, dated**. |

<p align="center"><img src="docs/dashboard.png" width="92%" alt="GroundTruth dashboard: retrieval pipeline with per-feature reranker scores on the left; a grounded answer with a 'sources disagree' box and the highlighted evidence span on the right"></p>

<p align="center">
<img src="docs/readme/refusal-contradiction.svg" width="100%" alt="Animated diagram: an unsupported claim with a wrong number is flagged and dropped, two conflicting claims about Tethra's ice shell (24 km in 2030, 18 km in 2029) are shown side by side with their dates, and an unanswerable question is refused as not in the documents">
</p>

<img src="docs/divider.svg" width="100%" alt="">

## 🧬 How it works

<p align="center"><img src="docs/pipeline.svg" width="100%" alt="Pipeline: question to BM25 and TF-IDF, reciprocal rank fusion, reranker, confidence gate (refuse below 0.55), citation check (unsupported sentences flagged and dropped, conflicts surfaced), cited answer"></p>

| Stage | What happens | Code |
|---|---|---|
| **Ingestion** | Markdown or text, with optional `title`/`date` front matter and `##` sections, is cut into chunks of about 40 words with 10 words of overlap. A chunk never splits a sentence. The cache is keyed by a SHA-256 fingerprint of the corpus and settings, so it can never be stale. | [ingest.py](groundtruth/ingest.py) |
| **Hybrid retrieval** | Okapi BM25 (k1 1.5, b 0.75) and TF-IDF cosine each return 20 candidates. Reciprocal rank fusion (k = 60) merges them. Every stage's scores are returned to the caller and drawn in the UI. | [retrieve.py](groundtruth/retrieve.py) |
| **Transparent reranker** | A hand-weighted sum of five features, each in [0, 1]. It is not a learned black box, and the weights were chosen on the dev split. | [config.py](groundtruth/config.py) |
| **Confidence gate** | IDF-weighted coverage of the question terms. Below 0.55 the answer is a refusal. | [retrieve.py](groundtruth/retrieve.py) |
| **Citation enforcement** | Every draft, extractive or LLM, goes through `enforce()`. A sentence is supported only if ≥ 80% of its IDF-weighted terms appear in one or two adjacent sentences of a cited chunk, its numbers appear literally, and its negations match. A sentence left with no citation is dropped, and the reason is reported. | [answer.py](groundtruth/answer.py) |
| **Contradictions** | Two sentences from different documents conflict when their wording overlaps heavily (Jaccard ≥ 0.6) but their numbers differ. If the question names one source (`HelixDB 3.x`, `2023`, `preliminary`), that source wins; otherwise both are shown, newest first. | [answer.py](groundtruth/answer.py) |

| Reranker feature | Weight | Meaning |
|---|---:|---|
| `coverage` | 0.40 | IDF-weighted share of question terms present in the chunk (title, headings and text) |
| `title` | 0.20 | IDF-weighted share of question terms in the document title or section headings |
| `fusion` | 0.20 | First-stage RRF score, normalised by the best candidate |
| `phrase` | 0.15 | Share of adjacent question-term pairs that also occur adjacently in the chunk |
| `recency` | 0.05 | Document date, min-max scaled across the corpus |

<details>
<summary><b>Mermaid version of the pipeline</b></summary>

```mermaid
flowchart LR
    Q[Question] --> T[Tokenise<br/>stopwords + light stemming]
    subgraph Retrieval
        T --> B[BM25<br/>top 20]
        T --> V[TF-IDF cosine<br/>top 20]
        B --> F[Reciprocal rank fusion<br/>k = 60]
        V --> F
        F --> R[Reranker<br/>coverage · phrase · title · fusion · recency]
    end
    R --> C{Confidence<br/>at or above 0.55?}
    C -- no --> X[Refuse:<br/>not in the documents]
    C -- yes --> E[Score every sentence<br/>of the top-5 chunks]
    E --> D[Merge corroborating duplicates<br/>use question terms to pick the right version<br/>surface contradictions]
    D --> G[Generator drafts<br/>extractive, or optional LLM]
    G --> K[Citation enforcement<br/>terms, numbers and negations checked against the cited span]
    K -- supported --> A[Answer + citations + highlights]
    K -- unsupported --> FL[Flagged and dropped]
```

</details>

<img src="docs/divider.svg" width="100%" alt="">

## 📊 The proof

<p align="center">
<img src="docs/readme/proof-strip.svg" width="100%" alt="Animated proof strip: 175 golden questions, faithfulness 1.000, citation coverage 1.000, doc recall@5 0.980, 90 tests passing">
</p>

Every number below was produced by `python -m groundtruth eval --save` and `python -m groundtruth ablate --save` on the built-in 61-document corpus. `sync-readme` copies the tables in verbatim, and **a test fails if this README and the recorded results ever disagree**. Runs are bit-for-bit reproducible: the `results sha256` hashes every per-question outcome except latency. The browser demo's **Run golden eval** button reproduces the same hash.

The golden set ([golden.jsonl](evals/golden.jsonl)) has **175 questions**:

- **123 answerable.**
- **24 must-refuse.**
- **16 near-duplicate.** The right version must win, and the sibling's value must not appear.
- **12 contradiction.** Both values must appear, and a conflict must be flagged.

A fixed hash of each question id puts about a third of them in **dev** and the rest in a held-out **test** split. Questions are also stratified by how much of their wording appears in the source.

### Golden-set scorecard

<!-- SCORECARD:START -->
| Metric | All | Dev | Test (held-out) |
|---|---:|---:|---:|
| Questions | 175 | 49 | 126 |
| Paraphrased questions (overlap < 0.75) | 35 | 7 | 28 |
| Doc recall@1 | 0.954 | 0.952 | 0.954 |
| Doc recall@5 | 0.980 | 0.976 | 0.982 |
| Doc MRR | 0.965 | 0.964 | 0.965 |
| Evidence recall@5 | 0.980 | 0.976 | 0.982 |
| Evidence MRR | 0.931 | 0.899 | 0.943 |
| Answer correctness | 0.789 | 0.857 | 0.762 |
| Citation precision | 0.893 | 0.902 | 0.888 |
| Citation coverage | 1.000 | 1.000 | 1.000 |
| Faithfulness | 1.000 | 1.000 | 1.000 |
| Correctness: high-overlap questions | 0.940 | 1.000 | 0.914 |
| Correctness: paraphrased questions | 0.314 | 0.286 | 0.321 |
| Accuracy when it answers | 0.889 | 0.925 | 0.874 |
| Refusal accuracy | 0.840 | 0.878 | 0.825 |
| Refusal recall (must-refuse) | 0.750 | 0.714 | 0.765 |
| False-refusal rate | 0.146 | 0.095 | 0.165 |
| Contradiction detection | 0.917 | 1.000 | 0.800 |
| Correct: answerable | 0.780 | 0.853 | 0.753 |
| Correct: near-duplicate | 0.812 | 1.000 | 0.800 |
| Correct: contradiction | 0.917 | 1.000 | 0.800 |
| Correct: refuse | 0.750 | 0.714 | 0.765 |
| Latency p50 / p95 (ms) | 2.15 / 4.79 | | |

results sha256: `e856097450dbca4dbae953bcfb70e1606a00e56675de8742d5af7989ac538872`
<!-- SCORECARD:END -->

### Ablation study

Every configuration runs on the same 175 questions with identical thresholds, and only the named component changes. In the top-1 stress regime, the composer sees only the first-ranked chunk, so ranking quality shows up directly in end-to-end correctness.

<!-- ABLATION:START -->
## All questions

| Configuration | Chunks | Recall@1 | Recall@k | Evid. recall@k | Evid. MRR | Correct | Paraphrased | Acc. when answering | Cit. precision | Faithful | Refusal acc. | Contradictions | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 only | 106 | 0.934 | 0.980 | 0.980 | 0.920 | 0.789 | 0.314 | 0.889 | 0.893 | 1.000 | 0.840 | 0.917 | 1.58 |
| Vector (TF-IDF) only | 106 | 0.927 | 0.980 | 0.980 | 0.917 | 0.789 | 0.314 | 0.889 | 0.893 | 1.000 | 0.840 | 0.917 | 1.46 |
| Hybrid (RRF) | 106 | 0.927 | 0.980 | 0.980 | 0.918 | 0.789 | 0.314 | 0.889 | 0.893 | 1.000 | 0.840 | 0.917 | 1.44 |
| Hybrid + reranker (default) | 106 | 0.954 | 0.980 | 0.980 | 0.931 | 0.789 | 0.314 | 0.889 | 0.893 | 1.000 | 0.840 | 0.917 | 1.71 |
| Hybrid + reranker, chunk 20 words | 220 | 0.940 | 0.974 | 0.967 | 0.903 | 0.777 | 0.257 | 0.900 | 0.931 | 1.000 | 0.823 | 0.917 | 1.13 |
| Hybrid + reranker, chunk 120 words | 61 | 0.940 | 0.980 | 0.980 | 0.940 | 0.789 | 0.314 | 0.882 | 0.884 | 1.000 | 0.846 | 0.917 | 2.37 |

## Held-out test split

| Configuration | Chunks | Recall@1 | Recall@k | Evid. recall@k | Evid. MRR | Correct | Paraphrased | Acc. when answering | Cit. precision | Faithful | Refusal acc. | Contradictions | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 only | 106 | 0.927 | 0.982 | 0.982 | 0.924 | 0.762 | 0.321 | 0.874 | 0.888 | 1.000 | 0.825 | 0.800 | 1.49 |
| Vector (TF-IDF) only | 106 | 0.927 | 0.982 | 0.982 | 0.924 | 0.762 | 0.321 | 0.874 | 0.888 | 1.000 | 0.825 | 0.800 | 1.45 |
| Hybrid (RRF) | 106 | 0.927 | 0.982 | 0.982 | 0.926 | 0.762 | 0.321 | 0.874 | 0.888 | 1.000 | 0.825 | 0.800 | 1.40 |
| Hybrid + reranker (default) | 106 | 0.954 | 0.982 | 0.982 | 0.943 | 0.762 | 0.321 | 0.874 | 0.888 | 1.000 | 0.825 | 0.800 | 1.70 |
| Hybrid + reranker, chunk 20 words | 220 | 0.954 | 0.982 | 0.973 | 0.910 | 0.738 | 0.250 | 0.870 | 0.922 | 1.000 | 0.802 | 0.800 | 1.13 |
| Hybrid + reranker, chunk 120 words | 61 | 0.936 | 0.982 | 0.982 | 0.947 | 0.762 | 0.321 | 0.865 | 0.874 | 1.000 | 0.833 | 0.800 | 2.30 |

## Top-1 stress regime (all questions)

| Configuration | Chunks | Recall@1 | Recall@k | Evid. recall@k | Evid. MRR | Correct | Paraphrased | Acc. when answering | Cit. precision | Faithful | Refusal acc. | Contradictions | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 only | 106 | 0.934 | 0.891 | 0.864 | 0.864 | 0.703 | 0.286 | 0.789 | 0.979 | 1.000 | 0.829 | 0.000 | 0.72 |
| Vector (TF-IDF) only | 106 | 0.927 | 0.884 | 0.861 | 0.861 | 0.697 | 0.257 | 0.788 | 0.978 | 1.000 | 0.823 | 0.000 | 0.72 |
| Hybrid (RRF) | 106 | 0.927 | 0.884 | 0.861 | 0.861 | 0.697 | 0.257 | 0.788 | 0.978 | 1.000 | 0.823 | 0.000 | 0.77 |
| Hybrid + reranker (default) | 106 | 0.954 | 0.911 | 0.887 | 0.887 | 0.709 | 0.257 | 0.791 | 0.986 | 1.000 | 0.834 | 0.000 | 1.07 |
<!-- ABLATION:END -->

`k` is the number of chunks the composer sees: 5 by default and 1 in the stress regime. Latency is wall-clock time on a low-power dual-core laptop; it is the only number that is not reproducible.

### What the numbers say

- **🎯 Retrieval is strong, and the reranker earns its place.**
  - The right document ranks first for 95.4% of questions.
  - The reranker lifts recall@1 from 0.927 to 0.954, on all questions and on the held-out split.
  - End-to-end correctness is **flat at 0.789** across BM25, TF-IDF, hybrid and reranked, because the composer re-reads all top-5 chunks. Ranking only matters in the top-1 regime, where correctness goes from 0.697 to 0.709.
  - Hybrid fusion does **not** beat BM25 here (recall@1 0.934 vs 0.927), because both scorers are lexical. Hybrid stays because it is the slot a semantic retriever plugs into.
- **🔒 Faithfulness and citation coverage are 1.000 by construction, not a claim of skill.** The extractive composer copies sentences verbatim, and the evaluator re-checks each one with a stricter test than `enforce()`. These metrics guard the LLM path and future changes.
- **🧪 Paraphrase is the known weakness.** See the callout below.

> [!IMPORTANT]
> **Paraphrased questions score 0.314; high-overlap questions score 0.940.** When a question uses the documents' own wording, it is answered correctly 94.0% of the time. The 35 questions phrased in other words ("vacation days" for "paid time off") score 31.4%. This is the limit of lexical retrieval, TF-IDF and BM25, and it is disclosed rather than tuned away. Most of these misses end as refusals rather than wrong answers, which is why *accuracy when it answers* is 0.889.

### 🚦 The CI gate

`python -m groundtruth gate` compares 13 metrics with [baseline.json](evals/baseline.json) and **exits 1 on any drop**. It passes on the baseline and fails on every regression below:

| Regression | Exit | Failing metrics |
|---|:---:|---|
| *(baseline)* | **0** | none |
| `--no-rerank` | **1** | recall@1, MRR, evidence MRR |
| `--mode bm25 --no-rerank` | **1** | recall@1, MRR, evidence MRR |
| `--mode bm25` | **1** | evidence MRR |
| `--mode vector --no-rerank` | **1** | recall@1, MRR, evidence MRR |

On every push, [CI](.github/workflows/ci.yml) runs on Python 3.11 and 3.14:

1. Runs the 90 tests.
2. Checks that the scorecard reproduces the recorded hash.
3. Checks that the gate exits 0 on the baseline and 1 on a planted regression.
4. Only then builds the Pyodide site and deploys it to GitHub Pages.

<details>
<summary><b>Methodology and honesty notes</b></summary>

- **No LLM judge.**
  - Correctness is substring matching of gold facts.
  - Faithfulness requires every content term and number of a sentence to appear in its cited span.
  - Citation precision is the share of citations that point at a relevant document.
- **The golden set is checked too.** `validate_golden()` checks that every gold fact occurs verbatim in its relevant documents, and that every forbidden value is absent from them.
- **Tuning used dev failures only.** The defaults were chosen by looking at dev failures alone: chunk size, refusal threshold, reranker weights, the question-framing stop-list, and the rule that a number in the question must appear in the sentence or the document title.
- **What changed after test results were first seen:**
  1. Evidence-level and recall@1 metrics were added because doc recall@5 was saturated. This was a measurement change, not a system change.
  2. The contradiction-overlap threshold went from 0.5 to 0.6 after a *unit test* showed "a day pass costs $8" being flagged against "a monthly pass costs $95".
  3. 22 paraphrased questions were added after an adversarial review found that the original questions reused document wording heavily. They lowered overall correctness from 0.856 to 0.789, and no system change was made to recover it.

  No question was ever removed or edited to improve a score.

</details>

<img src="docs/divider.svg" width="100%" alt="">

## ⚡ Quickstart

> [!TIP]
> To skip the install, use the **[live demo](https://abdullah-alam-dev.github.io/groundtruth/)**. It runs this exact Python package in your browser.

```bash
git clone https://github.com/abdullah-alam-dev/groundtruth && cd groundtruth
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app                                      # open http://localhost:8000 (add --port 8080 if 8000 is taken)
```

The dashboard has four pages:

- **Ask:** ranked chunks with per-stage scores, cited answers, highlighted evidence, and clearly marked refusal and conflict states.
- **Eval scorecard:** the recorded scorecard with every miss, plus a live **Run golden eval** button.
- **Ablation:** the comparison tables and a chart of any metric.
- **Corpus:** browse the documents and add your own.

## 🧰 CLI

```bash
python -m groundtruth ask "How thick is Tethra's ice shell?"   # cited answer, conflicts, flags
python -m groundtruth ask "..." --json                         # full per-stage trace
python -m groundtruth eval -v                                  # scorecard + every miss
python -m groundtruth eval --save                              # write evals/results/scorecard.{json,md}
python -m groundtruth gate                                     # exit 1 if any metric drops below evals/baseline.json
python -m groundtruth gate --mode vector --no-rerank           # watch the gate fail on a regression
python -m groundtruth ablate --save                            # write evals/results/ablation.{json,md}
python -m groundtruth sync-readme                              # copy saved tables into this README
python -m groundtruth index                                    # build/load the index and print stats
python scripts/build_site.py --out _site                       # static Pyodide site (serve _site/ with any web server)
python scripts/e2e_check.py https://abdullah-alam-dev.github.io/groundtruth/   # Playwright + Chrome check of the live site
```

`pip install -e .` also installs a `groundtruth` console command with the same subcommands.

## 📄 Add your own documents

- **Dashboard:** on the Corpus page, paste a title and the text. The document is indexed immediately. The server saves it to `user_docs/`; the browser demo keeps it in IndexedDB until you click **Reset demo data**.
- **CLI:** `python -m groundtruth ask "..." --docs path/to/folder another/file.md`
- **Server:** set `GROUNDTRUTH_DOCS=/path/one:/path/two` (use `;` on Windows) before starting `uvicorn`.

Files are `.md` or `.txt`. Front matter is optional; `date` feeds the recency feature and the "newest" label on conflicts:

```markdown
---
title: Travel Policy
date: 2025-03-01
---
## Flights
Economy class is required for flights under 6 hours.
```

Evals always use the built-in corpus, so your documents never change the recorded metrics.

<details>
<summary><b>Optional LLM generator</b></summary>

GroundTruth never needs a key. To have an LLM draft answers, set one of these:

```bash
export GEMINI_API_KEY=...                       # Gemini via its OpenAI-compatible endpoint (default model gemini-2.5-flash)
# or any OpenAI-compatible server:
export GROUNDTRUTH_LLM_BASE_URL=https://api.openai.com/v1
export GROUNDTRUTH_LLM_API_KEY=...
export GROUNDTRUTH_LLM_MODEL=your-model
```

Then tick **Draft with LLM** in the dashboard, or pass `--llm` to `ask`. The model gets the numbered top-5 chunks and must cite them as `[n]`.

Its output is treated as untrusted. A sentence is dropped and shown as flagged if it has no citation, or if the citation doesn't support it: a wrong number, a flipped negation, or invented content.

The LLM path is tested against a stubbed endpoint. It has not been run against a live provider in this repository, so treat the default model name as configuration to verify. The browser demo can't open sockets, so it always uses the extractive generator.

</details>

<img src="docs/divider.svg" width="100%" alt="">

## 🧱 Architecture

One framework-free router ([router.py](groundtruth/router.py)) serves the same API to two front doors:

- **The server:** FastAPI ([app.py](app.py)) handles validation and static files.
- **The browser:** [web.py](web.py) runs inside Pyodide, and the dashboard calls `web.handle(method, path, body)` instead of `fetch`.
  - The chunk index is prebuilt at deploy time.
  - Documents you add and your eval-run history live in IndexedDB, so they survive a reload.

```
groundtruth/   text.py · config.py · ingest.py · retrieve.py · answer.py · llm.py
               pipeline.py · evals.py · ablate.py · cli.py · router.py
corpus/        61 built-in documents (northwind HR, helixdb docs, avalon city services, aurora mission)
evals/         golden.jsonl · baseline.json · results/ (scorecard + ablation, json + md)
static/        index.html, the entire dashboard (vanilla HTML/CSS/JS)
app.py         FastAPI app (validation + static files; logic in groundtruth/router.py)
web.py         browser entry point for Pyodide (same router)
scripts/       build_site.py (GitHub Pages build) · e2e_check.py (Playwright check of the live site)
tests/         pytest suite (90 tests)
docs/          README artwork (SVG) · demo.gif · dashboard.png
```

## 🚧 Limitations

- **Lexical only.** Paraphrased questions score 31.4% because there are no embeddings and no synonyms. Most of these misses are refusals rather than wrong answers, but they are still misses.
- **Extractive answers are clipped.** The composer quotes up to three sentences. It doesn't resolve pronouns or join facts that span sentences.
- **Contradiction detection is numeric.** It catches conflicting numbers, dates and amounts, but not purely verbal contradictions such as "automatic" vs "manual".
- **Refusal is a single threshold.** 14.6% of answerable questions are refused, and 25% of must-refuse traps still get an answer. For example, *"What is the default port of HelixDB 4.x?"* matches a real passage on every word except the version number.
- **The corpus is small.** It has 61 short fictional documents, so world knowledge can't leak into answers. At this size, document-level retrieval is close to saturated, so the differences between ablation configurations are small.
- **The stemmer is a tiny rule set, not Porter.** It is predictable, but it misses forms like *retention* vs *retained*.

## 🔭 Roadmap

- A small local embedding model behind the existing hybrid slot, measured with the same ablation. The target is the paraphrase gap.
- An entailment-style support checker for LLM drafts, added alongside the lexical checks rather than replacing them.
- Verbal contradiction detection (antonym and negation pairs) and pronoun-aware sentence windows.
- A refusal threshold calibrated per corpus from the dev split.

## 📜 License

MIT. See [LICENSE](LICENSE).

<img src="docs/divider.svg" width="100%" alt="">

<div align="center">

<h3>Every sentence cited. Every citation checked. Every number measured.</h3>

<a href="https://abdullah-alam-dev.github.io/groundtruth/"><img src="docs/live-button.svg" width="340" alt="▶ Try it live in your browser"></a>

<sub>…or run <code>python -m groundtruth gate</code> and watch it hold the line.</sub>

</div>
