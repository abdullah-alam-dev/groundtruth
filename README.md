# GroundTruth

**Live demo: [abdullah-alam-dev.github.io/groundtruth](https://abdullah-alam-dev.github.io/groundtruth/)**. The real Python engine runs in your browser via Pyodide, with no server and no API key.

**RAG that proves every sentence.** Hybrid retrieval, a transparent reranker, citation enforcement on every claim, refusal when the documents don't support an answer, and a golden evaluation set that gates quality in CI. No API key, no model downloads, fully deterministic.

![GroundTruth dashboard: a question whose sources disagree, with per-stage retrieval scores, cited answer sentences and the highlighted supporting text](docs/dashboard.png)

Every answer sentence carries citations to chunk ids, and a deterministic checker verifies each one against the exact span it cites. A sentence the documents can't support is dropped and flagged, never shown as fact. When sources disagree, GroundTruth shows both claims with their dates instead of merging them. When retrieval can't cover the question, it refuses.

| | |
|---|---|
| Retrieval | BM25 + TF-IDF cosine, fused with reciprocal rank fusion, then a feature-based reranker whose per-feature scores you can see |
| Answering | Extractive composer by default (key-free); any OpenAI-compatible LLM or Gemini can draft instead, behind the same citation gate |
| Guarantees | Every sentence cited · every number and negation checked against the source · refusal below a confidence threshold · contradictions surfaced |
| Evaluation | 175-question golden set (answerable, must-refuse, contradiction, near-duplicate, paraphrased), fixed dev/test split, deterministic metrics, CI gate |
| Footprint | Python 3.11+, FastAPI + uvicorn at runtime; the whole golden set runs in about a second |

## How it works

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

1. **Ingestion** ([groundtruth/ingest.py](groundtruth/ingest.py)). Markdown/text files with optional front matter (`title`, `date`) and `##` sections are split into sentence-aligned chunks. The defaults are about 40 words with 10 words of overlap, and a chunk never cuts a sentence in half. Each chunk keeps its document, title, date, sections and position. Chunks are cached as JSON under `.gt_index/`, keyed by a SHA-256 fingerprint of the corpus and chunking settings, so a stale cache can't be served.
2. **Retrieval** ([groundtruth/retrieve.py](groundtruth/retrieve.py)). Okapi BM25 (k1 = 1.5, b = 0.75, Lucene idf) and TF-IDF cosine (sublinear tf, smoothed idf, L2-normalised) each return 20 candidates. Reciprocal rank fusion merges them. The reranker then reorders the fused list with a weighted sum of five features, each scaled to [0, 1]. The scores from every stage are returned and shown in the dashboard.
3. **Grounded answering** ([groundtruth/answer.py](groundtruth/answer.py)). Every sentence of the top-5 chunks is scored against the question. The best sentences are drafted, and every draft (extractive or LLM) goes through `enforce()`, which checks:
   - at least 80% of the sentence's IDF-weighted content terms appear in one or two adjacent sentences of a cited chunk;
   - every number in the sentence appears literally in that span;
   - negations match.

   Citations that don't support their sentence are removed. A sentence with no supporting citation is dropped and reported with its reason. If the question names a number, such as a version (`3.x`) or a year (`2024`), only sentences whose own text or document title contains that number can answer it.
4. **Contradictions.** Two sentences from different documents conflict when their wording overlaps heavily (Jaccard of non-number terms ≥ 0.6) but their numbers differ. If something in the question matches only one source's title (`HelixDB 3.x`, `preliminary`, `2023`), that source wins and the other is ignored with a note. Otherwise both claims are shown with their dates, newest first.
5. **Evals and gate** ([groundtruth/evals.py](groundtruth/evals.py)) and the **ablation study** ([groundtruth/ablate.py](groundtruth/ablate.py)) are covered below.

### Reranker weights

The reranker is a deterministic, hand-weighted scorer, not a learned model. Weights were chosen on the dev split and sum to 1 ([groundtruth/config.py](groundtruth/config.py)):

| Feature | Weight | Meaning |
|---|---:|---|
| `coverage` | 0.40 | IDF-weighted share of question terms present in the chunk (title, headings and text) |
| `title` | 0.20 | IDF-weighted share of question terms in the document title or section headings |
| `fusion` | 0.20 | First-stage RRF score, normalised by the best candidate |
| `phrase` | 0.15 | Share of adjacent question-term pairs that also occur adjacently in the chunk |
| `recency` | 0.05 | Document date, min-max scaled across the corpus |

## Results

Every number below was produced by `python -m groundtruth eval --save` and `python -m groundtruth ablate --save` on the built-in corpus. They are copied here verbatim by `python -m groundtruth sync-readme`, and a test fails if the README and the recorded results ever disagree. Runs are bit-for-bit reproducible: the `results sha256` hashes every per-question outcome except latency.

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

How to read it:

- **Retrieval is strong, and answer selection is the bottleneck.** The right document is ranked first for 95% of questions, and the chunk that contains the gold fact is in the top 5 for 98%.
- **Paraphrase is the main weakness, and it is measured, not hidden.** Questions that reuse the documents' wording are answered correctly 94.0% of the time. The 35 questions that mostly use other words ("vacation days" for "paid time off") score 31.4%. Retrieval and the confidence check are purely lexical, so most of these end in a refusal rather than a wrong answer. That trade-off is why *accuracy when it answers* (0.889) is the number to watch.
- **Faithfulness and citation coverage are 1.000 by construction** for the extractive composer, because it copies sentences verbatim and the evaluator re-checks each one with a stricter test than `enforce()` uses. These two metrics guard the LLM path and future changes. They are not a claim of skill.
- **Must-refuse questions** are refused 75% of the time. The misses are traps such as *"What is the default port of HelixDB 4.x?"*, where every word except the version number matches a real passage.

### Ablation study

Every configuration runs on the same 175 questions with identical thresholds, and only the named component changes. The top-1 stress regime makes the composer use only the first-ranked chunk, so ranking quality shows up directly in end-to-end correctness.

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

`k` is the number of chunks given to the composer: 5 in the default regime and 1 in the stress regime. Latency is wall-clock time on a low-power dual-core laptop and varies between runs. It is the only number that is not reproducible.

What the ablation shows, and what it doesn't:

- **The reranker earns its place.** It lifts doc recall@1 from 0.927 (hybrid) to 0.954 on all questions, and from 0.927 to 0.954 on the held-out split. With only one chunk available (stress regime), it raises correctness from 0.697 to 0.709 and evidence recall from 0.861 to 0.887.
- **Hybrid fusion does *not* beat BM25 on this corpus.** BM25-only has slightly higher recall@1 (0.934 vs 0.927) and stress correctness (0.703 vs 0.697). Both first-stage scorers are lexical, so fusing them adds little signal. Hybrid is kept because it is the slot a semantic retriever plugs into, but on this corpus the data does not support claiming it helps.
- **With 5 chunks, the first-stage choice doesn't change end-to-end correctness** (0.789 for all four). The composer re-reads every sentence of the top 5, and 98% of gold chunks are already in the top 5. Ranking matters once the composer sees less context.
- **Chunk size is a trade-off.** 20-word chunks give the most precise citations (0.931 vs 0.893) but lose correctness (0.777) because facts get split from their context. 120-word chunks, roughly whole documents here, rank evidence slightly better (evidence MRR 0.940) but cite less precisely (0.884). 40 words was chosen on the dev split.

### Evaluation methodology and honesty notes

- **Golden set** ([evals/golden.jsonl](evals/golden.jsonl)): 175 questions of five types:

  | Type | Count | How it is scored |
  |---|---:|---|
  | Answerable | 123 | Gold facts must appear in the answer |
  | Near-duplicate | 16 | The right version must win, and the sibling document's value must *not* appear |
  | Contradiction | 12 | Both values must appear and a conflict must be surfaced |
  | Must-refuse | 24 | The answer must be a refusal |

  `validate_golden()` checks that every gold fact occurs verbatim in its relevant documents and that every forbidden value is absent from them.
- **Split.** A fixed hash of each question id puts about a third of the questions in **dev** and the rest in **test**. Defaults (chunk size, refusal threshold, reranker weights, the question-framing stop-list, the rule that a number in the question must be in the sentence or title) were chosen by looking at dev failures only.
- **What changed after test results were first seen,** listed for transparency:
  1. Evidence-level and recall@1 metrics were added because doc recall@5 was saturated. This was a measurement change, not a system change.
  2. The contradiction-overlap threshold was raised from 0.5 to 0.6 after a *unit test* showed "a day pass costs $8" being flagged against "a monthly pass costs $95".
  3. **22 paraphrased questions were added after an adversarial review** found that the original questions reused document wording heavily (median 80% term overlap). They lowered overall correctness from 0.856 to 0.789, and no system change was made to recover it.

  No question was ever removed or edited to improve a score.
- **No LLM judge.** Correctness is substring matching of gold facts. Faithfulness requires every content term and number of a sentence to appear in its cited span. Citation precision is the share of citations that point at a relevant document.

## Live demo (runs in your browser)

The [live demo](https://abdullah-alam-dev.github.io/groundtruth/) is a static GitHub Pages site. Pyodide runs the unmodified `groundtruth` package in the browser, and the dashboard calls `web.handle(method, path, body)` instead of `fetch`. The server ([app.py](app.py)) and the browser ([web.py](web.py)) both delegate to one framework-free router ([groundtruth/router.py](groundtruth/router.py)), so they serve the same API from the same code.

- **Same results.** The *Run golden eval* button on the Scorecard page re-runs all 175 questions in the browser. It reproduces the recorded results hash `e856097450dbca4d…` exactly (138/175 correct).
- **Persistence.** Documents you add and your eval-run history are stored in IndexedDB (Emscripten IDBFS, synced after every write), so they survive a reload. **Reset demo data** on the Corpus page clears both.
- **First load.** The loading screen shows each real step: downloading Pyodide (about 10 MB, cached afterwards), loading the 95 KB GroundTruth bundle, opening storage, and building the index. If the CDN can't be reached, it shows a retry message instead of hanging.
- **Browser limits.**
  - Browsers can't open raw sockets, so the optional LLM generator is unavailable and every answer uses the extractive generator. The page says so.
  - The browser build uses no threads.
  - The chunk index is prebuilt at deploy time and shipped in the bundle.

Every push to `master` runs the tests on Python 3.11 and 3.14 and checks that the golden scorecard reproduces the recorded hash. It then checks that `gate` exits 0 on the baseline and exits 1 on a planted regression (`--mode vector --no-rerank`). Only then does it build the site with [scripts/build_site.py](scripts/build_site.py) and publish it to the `gh-pages` branch. [scripts/e2e_check.py](scripts/e2e_check.py) drives the live site in Chrome via Playwright: it asks questions, replays a shared trace link, runs an eval, reloads, checks the 375 px layout, and fails on any console, page or network error.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app                                      # open http://localhost:8000 (add --port 8080 if 8000 is taken)
```

The dashboard has four pages:

- **Ask.** Retrieved chunks arrive with BM25, vector, RRF and rerank scores. The answer builds sentence by sentence, and clicking a citation highlights the exact supporting text. Refusals and source conflicts each have their own clearly marked state.
- **Eval scorecard.** Shows the recorded scorecard, including every miss.
- **Ablation.** Shows the comparison tables and a chart of any metric.
- **Corpus.** Lists all documents and lets you add your own.

## CLI

```bash
python -m groundtruth ask "How thick is Tethra's ice shell?"   # cited answer, conflicts, flags
python -m groundtruth ask "..." --json                         # full per-stage trace
python -m groundtruth eval -v                                  # scorecard + every miss
python -m groundtruth eval --save                              # write evals/results/scorecard.{json,md}
python -m groundtruth gate                                     # exit 1 if any metric drops below evals/baseline.json
python -m groundtruth gate --mode vector --no-rerank           # see the gate fail on a regression
python -m groundtruth ablate --save                            # write evals/results/ablation.{json,md}
python -m groundtruth sync-readme                              # copy saved tables into this README
python -m groundtruth index                                    # build/load the index and print stats
python scripts/build_site.py --out _site                       # static Pyodide site (serve _site/ with any web server)
python scripts/e2e_check.py https://abdullah-alam-dev.github.io/groundtruth/   # needs playwright + Chrome
```

`pip install -e .` also installs a `groundtruth` console command with the same subcommands.

**The CI gate.** [.github/workflows/ci.yml](.github/workflows/ci.yml) installs `requirements.txt`, then runs the 90 tests, the scorecard and `gate` on every push, on Python 3.11 and 3.14. `gate` exits 0 on the baseline and 1 on any regression; the planted `--mode vector --no-rerank` run fails on recall@1, MRR and evidence MRR. The gate compares 13 metrics with [evals/baseline.json](evals/baseline.json) and fails on any drop. To accept an intentional change, run `python -m groundtruth gate --update-baseline` and commit the new baseline with the change that caused it.

## Add your own documents

- **Dashboard:** on the Corpus page, paste a title and text. It is saved to `user_docs/` and indexed immediately, and you can remove it again.
- **CLI:** `python -m groundtruth ask "..." --docs path/to/folder another/file.md`
- **Server:** set `GROUNDTRUTH_DOCS=/path/one:/path/two` (use `;` as the separator on Windows) before starting `uvicorn`.

Files are `.md` or `.txt`. Optional front matter:

```markdown
---
title: Travel Policy
date: 2025-03-01
---
## Flights
Economy class is required for flights under 6 hours.
```

`date` feeds the recency feature and the "newest" label on conflicts. Evals always use the built-in corpus only, so your documents never change the recorded metrics.

## Optional LLM generator

GroundTruth never needs a key. To have an LLM draft answers, set one of these:

```bash
export GEMINI_API_KEY=...                       # Gemini via its OpenAI-compatible endpoint (default model gemini-2.5-flash)
# or any OpenAI-compatible server:
export GROUNDTRUTH_LLM_BASE_URL=https://api.openai.com/v1
export GROUNDTRUTH_LLM_API_KEY=...
export GROUNDTRUTH_LLM_MODEL=your-model
```

Then tick **Draft with LLM** in the dashboard or pass `--llm` to `ask`. The model gets the numbered top-5 chunks and must cite them as `[n]`. Its output is untrusted: sentences without a citation, or with a citation that doesn't support them (wrong number, flipped negation, invented content), are dropped and shown as flagged. The LLM path is covered by tests against a stubbed endpoint. It has not been run against a live provider in this repository, so treat the default Gemini model name as configuration to verify.

## Limitations

- **Lexical only.** Paraphrased questions score 31.4% because there are no embeddings or synonyms. Most of them are refused rather than answered wrongly, but they are still misses.
- **Extractive answers are clipped.** The composer quotes up to three sentences. It doesn't resolve pronouns or join facts that span sentences: *"What causes HX-104?"* returns the sentence that names the error, not the following one that gives the cause.
- **Contradiction detection is numeric.** It catches conflicting numbers, dates and amounts between similarly worded sentences. It does not catch purely verbal contradictions ("automatic" vs "manual").
- **Refusal is a single confidence threshold** on IDF-weighted query coverage. Some answerable questions (14.6%) are refused, and 25% of must-refuse traps still get an answer.
- **Small corpus.** The corpus has 61 short fictional documents; it is fictional so that world knowledge can't leak into answers. Doc-level retrieval is close to saturated at this size, so the ablation's retrieval differences are small. Larger corpora will separate the configurations more.
- **The stemmer is a tiny rule set, not Porter.** It is predictable but misses forms like *retention* vs *retained*.

## Roadmap

- A semantic first-stage retriever (a small local embedding model) behind the existing hybrid slot, measured with the same ablation. The paraphrase gap is the target.
- An entailment-style support checker for LLM drafts, kept alongside the lexical checks rather than replacing them.
- Verbal contradiction detection (antonym and negation pairs) and pronoun-aware sentence windows in the composer.
- Calibrating the refusal threshold per corpus from the dev split.

## Project layout

```
groundtruth/   text.py · config.py · ingest.py · retrieve.py · answer.py · llm.py · pipeline.py · evals.py · ablate.py · cli.py · router.py
corpus/        61 built-in documents (northwind HR, helixdb docs, avalon city services, aurora mission)
evals/         golden.jsonl · baseline.json · results/ (scorecard + ablation, json + md)
static/        index.html, the entire dashboard (vanilla HTML/CSS/JS)
app.py         FastAPI app (validation + static files; logic in groundtruth/router.py)
web.py         browser entry point for Pyodide (same router)
scripts/       build_site.py (GitHub Pages build) · e2e_check.py (Playwright check of the live site)
tests/         pytest suite (90 tests)
```

## License

MIT. See [LICENSE](LICENSE).
