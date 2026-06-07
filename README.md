# RAG Lab — Apply & Evaluate Modern RAG Approaches

A portfolio project that **implements and benchmarks the retrieval
architectures** from an article **I wrote**:

> **RAG: Dead or Alive? A Step-by-Step Guide to Modern RAG Approaches**
> https://tech-blogs.eloelo.in/rag-dead-or-alive-a-step-by-step-guide-to-modern-rag-approaches-90d3c32b26c1

This repo turns that article into working code: every approach described in
the blog (Vector RAG, Knowledge Graph RAG, HyDE, RAPTOR, CRAG, Self-RAG,
Agentic RAG) is a real, runnable pipeline behind one common interface, plus a
small evaluation harness that scores them all on the same corpus and queries.

> Runs **fully offline** out of the box (deterministic local embeddings + a
> small templated responder). Set `OPENAI_API_KEY` to switch to real OpenAI
> embeddings and generation — no code changes needed.

This README is intentionally verbose: it doubles as my **personal code notes**,
walking through every file, function, and design decision.

---

## Table of contents

1. [Big picture / data flow](#1-big-picture--data-flow)
2. [Quick start](#2-quick-start)
3. [Project structure](#3-project-structure)
4. [`rag_lab/providers.py` — embeddings & LLM](#4-rag_labprovidrspy--embeddings--llm)
5. [`rag_lab/corpus.py` — knowledge base & eval set](#5-rag_labcorpuspy--knowledge-base--eval-set)
6. [`rag_lab/vector_store.py` — vector store](#6-rag_labvector_storepy--vector-store)
7. [`rag_lab/pipelines/base.py` — pipeline interface](#7-rag_labpipelinesbasepy--pipeline-interface)
8. [The 7 pipelines, line by line](#8-the-7-pipelines-line-by-line)
9. [`rag_lab/evaluation.py` — metrics & harness](#9-rag_labevaluationpy--metrics--harness)
10. [`main.py` — the CLI](#10-mainpy--the-cli)
11. [Mapping article → code](#11-mapping-article--code)
12. [Extending it](#12-extending-it)

---

## 1. Big picture / data flow

Every pipeline shares the same skeleton. They differ in **what happens at the
arrows**:

```
documents ──index()──> [pipeline-specific index]
                              │
question ──query()──> retrieve ──> (optional extra steps) ──> generate ──> RAGResult
                                                                              │
                                                            evaluation.py scores it
```

- `index(documents)` is called once to build whatever structure the approach
  needs (a vector store, a graph, a cluster hierarchy…).
- `query(question, top_k)` returns a `RAGResult` containing the answer, the
  retrieved chunks, how many LLM calls were used, and a step-by-step `trace`.
- Two backends sit behind everything via `Provider`: **OpenAI** (if a key is
  present) or a **deterministic offline** fallback so the project always runs.

Key idea: the *interface* is fixed (`RAGPipeline`), so the evaluation harness
can treat all 7 approaches identically and compare them fairly.

---

## 2. Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Benchmark every approach on the eval set
python main.py evaluate

# Run one question through every pipeline (with reasoning trace)
python main.py ask "Why was I stressed last month?" --trace

# Restrict to a single pipeline
python main.py ask "API slow" --pipeline "HyDE" --trace
```

Use real models instead of the offline fallback:

```bash
export OPENAI_API_KEY=sk-...
python main.py evaluate
```

---

## 3. Project structure

```
main.py                     # CLI: `evaluate` and `ask`
requirements.txt
rag_lab/
  __init__.py
  providers.py              # embeddings + LLM (OpenAI or offline fallback)
  corpus.py                 # toy KB, KG triples, labelled eval queries
  vector_store.py           # in-memory cosine vector store
  evaluation.py             # metrics + benchmark harness
  pipelines/
    __init__.py             # registry: ALL_PIPELINES
    base.py                 # RAGPipeline interface + RAGResult
    vector_rag.py           # 1. Vector RAG
    graph_rag.py            # 2. Knowledge Graph RAG
    hyde_rag.py             # 3. HyDE
    raptor_rag.py           # 4. RAPTOR
    crag.py                 # 5. CRAG
    self_rag.py             # 6. Self-RAG
    agentic_rag.py          # 7. Agentic RAG
```

---

## 4. `rag_lab/providers.py` — embeddings & LLM

This is the abstraction layer that lets everything else stay backend-agnostic.

### Constants & helpers

- `_EMBED_DIM = 256` — dimensionality of the **offline** embeddings.
- `_l2_normalize(matrix)` — divides each row by its L2 norm (guards against
  divide-by-zero by setting zero norms to 1). **Why:** once vectors are unit
  length, cosine similarity becomes a plain dot product, which simplifies the
  vector store to a single matrix multiply.
- `_tokenize(text)` — lowercases and extracts `[a-z0-9]+` tokens via regex.
  Used by both the local embedder and the grounding metric.

### Offline embeddings — `_local_embed(texts) -> np.ndarray`

A dependency-free, deterministic embedding so the repo runs with no API key:

1. For each text, tokenize into words.
2. Build features = the words **plus** their character trigrams (each word is
   padded as `#word#` and sliced into 3-char windows). Trigrams give partial
   "subword" matching, so `retrieval` and `retrieve` share dimensions.
3. Hash each feature with MD5, take it modulo `_EMBED_DIM`, and increment that
   bucket — a classic **hashing trick / bag-of-features** vector.
4. L2-normalize the whole matrix.

> It's not semantically deep, but it's **reproducible** and good enough for a
> small corpus so every pipeline can run end to end offline.

### Offline LLM — `_local_generate(prompt, system) -> str`

A tiny extractive "responder" so generation works without a model:

1. Regex-parse the `CONTEXT:` and `QUESTION:` blocks out of the prompt.
2. If there's no context, return a graceful "I don't have context" message.
3. Otherwise split the context into sentences, score each by **token overlap
   with the question**, and return the top 2 sentences.

> This means even offline, answers are grounded in retrieved text, so the
> `Grounding` metric in evaluation is meaningful.

### The unified provider — `class Provider`

A `@dataclass` holding `backend` (`"openai"` / `"local"`), model names, and an
optional client.

- `Provider.auto()` — the factory used everywhere. If `OPENAI_API_KEY` is set
  **and** the `openai` package imports, it returns an OpenAI-backed provider;
  otherwise it falls back to `"local"`. The `try/except` means a missing
  package never crashes the app.
- `embed(texts)` — returns an L2-normalized `(n, dim)` matrix. OpenAI path
  calls `embeddings.create`; local path calls `_local_embed`. Empty input
  returns an empty `(0, dim)` array (avoids edge-case crashes).
- `embed_one(text)` — convenience wrapper returning a single vector.
- `generate(prompt, system)` — OpenAI path builds a chat-completions message
  list with `temperature=0.0` (deterministic); local path calls
  `_local_generate`.

**Design note:** every pipeline depends only on `Provider`, never on OpenAI
directly. Swapping backends is a one-line change.

---

## 5. `rag_lab/corpus.py` — knowledge base & eval set

The toy data, themed on the article's **AI Companion** hybrid example.

### `@dataclass Document`

Fields: `doc_id`, `title`, `text`, `section` (`overview` / `engineering` /
`product`). `section` exists so structural/section-aware retrieval ideas have
metadata to work with.

### `DOCUMENTS: List[Document]`

12 short documents (`d1`–`d12`). They deliberately cover different *query
shapes* so different architectures can shine:

- `d1`, `d2`, `d12` → vector/factual recall and chunking/engineering facts.
- `d3`, `d10` → relationships (good for the graph approach).
- `d4` → HyDE (vague-query handling).
- `d5` → RAPTOR (hierarchical summaries).
- `d6`, `d7`, `d11` → CRAG / Self-RAG / detector safety layer.
- `d8` → Agentic RAG.
- `d9` → AI companion memory.

### `TRIPLES: List[tuple[str, str, str]]`

`(head, relation, tail)` facts that build the knowledge graph, e.g.
`("User", "feels_stressed_about", "Work")`, `("Deadline", "leads_to",
"Stress")`. These encode the article's example graph and enable **multi-hop**
queries like *"Why was I stressed last month?"* (Stress ← Deadline ← Work).

### `@dataclass EvalQuery` + `EVAL_QUERIES`

Each eval query carries:
- `query` — the question text.
- `relevant_doc_ids` — the **gold labels** (which docs *should* be retrieved).
- `note` — why the query exists / what it stresses.

8 labelled queries span recall, precise lookup, vague keywords, relational,
product-memory, safety, self-reflection, and agentic reasoning. These labels
are what make precision/recall/MRR computable.

---

## 6. `rag_lab/vector_store.py` — vector store

A minimal in-memory store standing in for FAISS/pgvector/HNSW.

### `@dataclass Chunk`

`chunk_id`, `doc_id`, `text`, `title`. A chunk is a retrievable unit; here one
document = one chunk (kept simple), but RAPTOR adds extra summary chunks.

### `@dataclass ScoredChunk`

A `Chunk` plus a float `score`. This is the universal currency passed around
retrieval results.

### `class VectorStore`

- `__init__(provider)` — keeps a reference to the provider, an empty `chunks`
  list, and `_matrix = None` (the stacked embedding matrix).
- `add(chunks)` — embeds the chunk texts, appends to `chunks`, and `vstack`s
  the new embeddings onto `_matrix`. Supports incremental adds (used by RAPTOR
  to add summaries after leaves).
- `search(query, top_k)` — embeds the query then calls `search_vector`.
- `search_vector(query_vec, top_k)` — the core. Because all vectors are
  L2-normalized, **cosine similarity = `_matrix @ query_vec`** (one matmul).
  It `argsort`s descending, takes `top_k`, and returns `ScoredChunk`s.

**Why brute force:** it's `O(n·d)` which is perfect for a teaching corpus; the
comment marks exactly where a production ANN index would slot in.

---

## 7. `rag_lab/pipelines/base.py` — pipeline interface

The contract every approach implements.

### `PROMPT_TEMPLATE`

A single shared prompt: *"Answer using only the context below"* + `CONTEXT` +
`QUESTION`. Centralizing it keeps generation consistent across approaches (and
the offline responder relies on these exact `CONTEXT:` / `QUESTION:` markers).

### `@dataclass RAGResult`

What every `query()` returns:
- `answer: str`
- `retrieved: List[ScoredChunk]`
- `llm_calls: int` — cost proxy (1 for vanilla vector, 2 for HyDE, etc.).
- `trace: List[str]` — human-readable reasoning steps (shown by `ask --trace`).
- `retrieved_doc_ids` (property) — de-duplicated, order-preserving doc IDs,
  used by the evaluator to compare against gold labels.

### `class RAGPipeline`

- Class attrs `name` / `description` for display and registry lookup.
- `__init__(provider)` — stores the provider.
- `index(documents)` — no-op by default; subclasses override.
- `query(question, top_k)` — abstract; raises `NotImplementedError`.
- Shared helpers:
  - `_build_context(retrieved)` — joins chunks as `[doc_id] text` lines (the
    `[doc_id]` prefix lets you trace which doc a fact came from).
  - `_generate(question, retrieved)` — fills `PROMPT_TEMPLATE` and calls the
    provider. Most pipelines reuse this for the final answer.

---

## 8. The 7 pipelines, line by line

All live in `rag_lab/pipelines/`. Each subclasses `RAGPipeline`, sets
`name`/`description`, builds an index in `index()`, and implements `query()`.

### 1. Vector RAG — `vector_rag.py`
**Idea:** the baseline. Embed → store → top-k cosine.
- `index()` — wraps each document in a `Chunk` and adds to a `VectorStore`.
- `query()` — `store.search(question, top_k)` → `_generate()` →
  `RAGResult(llm_calls=1)`.
- This is the reference everything else is compared against.

### 2. Knowledge Graph RAG — `graph_rag.py`
**Idea:** traverse entities/relationships instead of text similarity →
multi-hop reasoning. `G = (V, E)`.
- `index()` — also builds a `networkx.DiGraph` from `TRIPLES` (edges carry a
  `relation` attribute) **and** keeps a vector store so graph facts can be
  backed by source docs.
- `query()`:
  1. Find **seed entities** = graph nodes whose name appears in the question.
  2. If none, gracefully **fall back to vector search**.
  3. Otherwise `_traverse(seeds)` does a `hops`-deep BFS over successors,
     collecting `A -relation-> B` path strings (deduped, order-preserved).
  4. Build a synthetic `graph` chunk from those paths, prepend it to vector
     hits, and generate. This grounds graph facts in real documents.
- `_traverse()` — the multi-hop engine; `hops=2` by default.

### 3. HyDE — `hyde_rag.py`
**Idea:** `q' = LLM(q)` — generate a hypothetical answer, retrieve with *that*
to help short/vague queries.
- `query()`:
  1. `HYDE_PROMPT` asks the model for a short plausible draft answer.
  2. Search with `f"{question}. {hypothetical}"` (original + draft combined, so
     a bad draft can't fully derail retrieval).
  3. Generate the real answer from those hits.
- `llm_calls=2` (one for the hypothetical, one for the final answer) — this is
  the concrete cost the article warns about.

### 4. RAPTOR — `raptor_rag.py`
**Idea:** `S_{n+1} = summarize(cluster(S_n))` — build a hierarchy so retrieval
can hit both specific chunks and high-level summaries.
- `index()`:
  1. Add all documents as **leaf** chunks.
  2. Embed them, run `AgglomerativeClustering` (n_clusters = `min(3, N)`).
  3. For each cluster, concatenate member texts and `SUMMARY_PROMPT` the model
     to produce a cluster summary; add each summary as an extra chunk whose
     `doc_id` records its members (`summary[d1,d2,...]`).
- `query()` — a normal vector search now spans **leaves + summaries**, so broad
  thematic questions can match a summary while specific ones match a leaf.
- Dependency: `scikit-learn`'s `AgglomerativeClustering`.

### 5. CRAG (Corrective RAG) — `crag.py`
**Idea:** `score = f(query, docs)` — validate retrieval; if weak, correct it.
- `query()`:
  1. Initial `top_k` retrieval; compute `_best()` = top hit's score.
  2. If `best < threshold` (default `0.25`) → **corrective action**: re-retrieve
     with `top_k * 2` to recover more candidates; else proceed.
  3. Generate from the (re-)retrieved top_k.
- The `trace` records whether it was confident or corrected. `_best()` is a
  tiny helper returning `retrieved[0].score` or `0.0`.

### 6. Self-RAG — `self_rag.py`
**Idea:** decide → generate → **verify grounding** → retry.
- `query()`:
  1. Reflect "is retrieval needed?" (always yes for this KB) — logged in trace.
  2. Retrieve + generate (LLM call #1).
  3. `_grounding_score(answer, retrieved)` = fraction of answer tokens that
     appear in retrieved context.
  4. If below `grounding_threshold` (default `0.15`) → re-retrieve wider and
     regenerate (LLM call #2). So `llm_calls` is **1 or 2** depending on the
     self-check — exactly the variable-cost behavior the article describes.
- `_grounding_score()` is a `@staticmethod` using `_tokenize`.

### 7. Agentic RAG — `agentic_rag.py`
**Idea:** `Answer = f(R1, R2, … Rn)` — decompose, retrieve iteratively,
synthesise.
- `query()`:
  1. `_decompose(question)` asks the model (via `DECOMPOSE_PROMPT`) for 1–3
     sub-questions; the response is cleaned (strip bullet/number prefixes,
     drop tiny lines) and falls back to the original question if parsing fails.
  2. Loop over sub-questions (capped at `max_steps=3`), retrieving 2 chunks
     each and **accumulating unique docs** (a `seen` set prevents duplicates).
  3. Sort gathered chunks by score, keep the top, and synthesise a final
     answer.
- `llm_calls = 2` (decompose + synthesise). The trace lists each sub-question.

---

## 9. `rag_lab/evaluation.py` — metrics & harness

Scores every pipeline on the same labelled queries.

### Metrics (per query, then averaged)

| Metric | Code meaning |
|--------|--------------|
| **Hit@k** | `1.0` if any retrieved doc is in `relevant_doc_ids`, else `0.0` |
| **Precision** | `len(hits) / len(retrieved_ids)` |
| **Recall** | `len(set(hits)) / len(relevant)` |
| **MRR** | `1 / rank` of the first relevant doc (else 0) |
| **Grounding** | answer↔context token overlap (key-free hallucination proxy) |
| **LLM calls** | `result.llm_calls` (cost proxy) |
| **Latency (s)** | wall-clock around `query()` via `time.perf_counter()` |

### Functions / classes

- `_grounding(answer, retrieved)` — same overlap idea as Self-RAG, reused here
  as a uniform metric.
- `@dataclass QueryScore` — all metrics for one query + the retrieved IDs.
- `@dataclass PipelineReport` — holds per-query scores; `_avg(attr)` averages a
  field; the `summary` property returns the metric dict used by the table.
- `score_query(eq, result, latency, top_k)` — the heart: compares
  `result.retrieved_doc_ids[:top_k]` against gold labels and computes every
  metric. MRR loops ranks until it finds the first relevant doc.
- `evaluate_pipeline(cls, provider, ...)` — instantiates a pipeline, calls
  `index()` once, then times `query()` for each eval query and collects scores.
- `evaluate_all(classes, provider, top_k)` — runs the above for every pipeline
  and returns a list of reports.

**Why these metrics:** they make the article's qualitative trade-offs
*quantitative* — e.g. you can literally see HyDE/Agentic cost more LLM calls,
and watch precision/recall shift per approach.

---

## 10. `main.py` — the CLI

Built with `argparse` + `rich` (pretty tables/colors).

- `cmd_evaluate(args)`:
  1. `Provider.auto()` and print which backend is active.
  2. `evaluate_all(ALL_PIPELINES, provider, top_k)`.
  3. Render a `rich` table (one row per pipeline, one column per metric).
  4. Print the **best-recall** pipeline as a headline.
- `cmd_ask(args)`:
  1. `Provider.auto()`.
  2. Optionally filter to a single pipeline via `--pipeline` (case-insensitive;
     errors with the valid list if unknown).
  3. For each selected pipeline: `index(DOCUMENTS)`, `query()`, then print the
     retrieved doc IDs, the answer, and — with `--trace` — every reasoning step.
- `main()` — wires two subcommands:
  - `evaluate [--top-k N]`
  - `ask QUESTION [--pipeline NAME] [--top-k N] [--trace]`

---

## 11. Mapping article → code

| Article section | Where it lives in code |
|-----------------|------------------------|
| Vector RAG | `pipelines/vector_rag.py` + `vector_store.py` |
| Knowledge Graph RAG (fraud rings, multi-hop) | `pipelines/graph_rag.py` + `TRIPLES` in `corpus.py` |
| HyDE (`q' = LLM(q)`) | `pipelines/hyde_rag.py` |
| RAPTOR (`S_{n+1}=summarize(cluster(S_n))`) | `pipelines/raptor_rag.py` |
| CRAG (validation step) | `pipelines/crag.py` |
| Self-RAG (verify grounding) | `pipelines/self_rag.py` |
| Agentic RAG (reasoning loop) | `pipelines/agentic_rag.py` |
| Hybrid AI-Companion architecture | the whole corpus + running several pipelines together |
| Engineering trade-offs (latency, LLM cost) | `llm_calls` + `Latency` columns in `evaluation.py` |

> **Note:** this project is based on an article I wrote — see the link at the
> top. The code is my hands-on implementation of those ideas.

---

## 12. Extending it

- **Add a corpus**: edit `rag_lab/corpus.py` (`DOCUMENTS`, `TRIPLES`, and the
  labelled `EVAL_QUERIES`).
- **Add a pipeline**: subclass `RAGPipeline`, implement `index` + `query`,
  return a `RAGResult`, then register the class in
  `rag_lab/pipelines/__init__.py` (`ALL_PIPELINES`).
- **Swap the backend**: set `OPENAI_API_KEY` for real models, or implement a
  new `Provider` (e.g. a local HF model) — nothing else changes.
