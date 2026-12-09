# RAG Document Assistant

A complete Retrieval-Augmented Generation (RAG) document assistant built in Python. The application ingests PDF and TXT files, creates embeddings, stores them in a persistent Chroma vector database, rewrites user questions, performs semantic and keyword retrieval, combines them with hybrid ranking, and answers questions using the retrieved evidence.

## Project Overview

This project demonstrates a full document Q&A pipeline for local development and experimentation. It is designed to be easy to run on Windows, modular, and ready to extend with more advanced retrieval methods.

## Architecture Diagram

```text
Documents (PDF/TXT)
        |
        v
Document Loader -> Chunking -> Embeddings -> Chroma Vector DB
        |                                      |
        v                                      v
Query Rewriting -> Hybrid Retrieval -> LLM Answering
```

## Features

- Reads PDF and TXT files from the documents folder
- Splits documents into sentence-aligned chunks (one idea per chunk), keeping back-references like "These vectors ..." with their sentence
- Generates embeddings with sentence-transformers/all-MiniLM-L6-v2
- Persists embeddings in Chroma
- Rewrites user questions before retrieval
- Performs semantic, BM25 keyword, and hybrid retrieval with a relevance gate and back-reference context expansion
- Reranks retrieved chunks with a cross-encoder (ms-marco-MiniLM-L-6-v2) before answering
- Displays source attribution for every answer
- Falls back gracefully if Ollama is unavailable

## Installation

1. Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Ensure Ollama is installed and running locally if you want the best LLM-backed responses.

## How to Run

1. Build the vector database:

```bash
python ingest.py
```

2. Launch the assistant:

```bash
python app.py
```

3. Ask questions such as:

- What is RAG?
- What is hybrid search?
- What is query rewriting?
- What documents are indexed?

## Document Management

The interactive menu can add, update, and delete individual documents. Add and update accept a PDF or TXT file path; deleting asks for the indexed filename (for example, `policy.pdf`).

- **Add:** A new source is chunked and embedded once. Uploading a file with the same name and changed contents replaces that source's chunks.
- **Duplicate detection:** SHA-256 hashes of file contents are stored in chunk metadata. If identical content is already indexed under any filename, the upload is reported as a duplicate of the existing source and no chunks or embeddings are added.
- **Update:** Replaces only the named source's chunks and embeddings with the new version.
- **Delete:** Removes only the named source's chunks from Chroma and removes its stored file. Deleting a source that is not indexed is a no-op.

These operations are incremental: they add or remove chunks for the affected source only and never rebuild or re-embed the other indexed documents. The full `python ingest.py` command remains available for an intentional complete rebuild.

## Technologies Used

- Python 3.11
- LangChain
- ChromaDB
- sentence-transformers
- pypdf
- Ollama

## Example Queries

- What is retrieval augmented generation?
- Explain semantic search.
- Explain keyword search.
- What is hybrid search?
- What is query rewriting?

## Chunking and Retrieval

**Chunking (`ingest.py`).** Text is cleaned (byte-order marks and layout whitespace removed) and split into sentences. Each sentence is one chunk, except that a sentence opening with a back-reference ("These vectors ...", "However ...") stays with the sentence it depends on, and fragments under 40 characters are merged forward. Sentences over 400 characters fall back to the recursive splitter. Every chunk records `chunk_index`, its position in the source file, and gets a stable id (`<source>::<chunk_index>`), so uploading the same file again replaces its chunks instead of duplicating them.

**Keyword search (`keyword_search.py`).** Okapi BM25 over content words: stop words and question scaffolding ("explain", "tell me about") are removed and a light suffix stemmer lets "stored"/"stores" and "embeddings"/"embedding" match. Adjacent query word pairs found in a chunk get a small bonus.

**Hybrid gate (`hybrid_search.py`).** A chunk is kept only if it is

1. semantically relevant: cosine similarity at least 0.5 and within 0.1 of the best match, or
2. a keyword rescue, used only when no chunk is a confident semantic match: it contains a rare exact query term (for example "BM25") or every content word of the question. Other chunks of the rescued document that are about as close semantically are kept too.

Kept chunks are ranked by `0.65 * semantic + 0.35 * normalised BM25`.

**Context expansion.** Small chunks can be incomplete: "Hybrid search combines both approaches ..." means nothing without the two sentences before it. When a selected chunk refers back ("both", "these", "the former"), the preceding chunk(s) of the same file are added, and adjacent chunks are merged into one passage in document order.

### Faithfulness verification

After generating an answer, the assistant compares each answer sentence with the sentences in the final retrieved context using cosine similarity from the same `sentence-transformers/all-MiniLM-L6-v2` embeddings instance used by Chroma retrieval. Similarity of `0.75` or higher is classified as supported; `0.45` to below `0.75` is weakly supported; lower scores are unsupported. These thresholds were checked against close grounded paraphrases (approximately `0.93`), a compressed grounded paraphrase (`0.58`), and unrelated claims (approximately `0.00`) using project document text.

The resulting `SUPPORTED`, `PARTIALLY_SUPPORTED`, or `UNSUPPORTED` verdict is diagnostic only. It is displayed with the answer and does not block, rewrite, or otherwise change the answer. Run the faithfulness evaluation with:

```bash
python evaluation/evaluate_faithfulness.py
```

After changing chunking, rebuild the index with `python ingest.py`.

### Retrieval evaluation

`python evaluation/evaluate_retrieval.py [--details]` scores retrieval without calling Ollama. It measures hit rate, MRR, precision (share of retrieved passages from the expected source), noisy cases, whether the expected answer keywords are in the retrieved text, and rejection of unsupported questions. It runs the main evaluation cases plus `evaluation/retrieval_probe_questions.json` (paraphrases and exact-term questions). See `RETRIEVAL_EVALUATION.md` for the before/after comparison.

### Reranking

After hybrid search, a cross-encoder (`reranker.py`, model `cross-encoder/ms-marco-MiniLM-L-6-v2`) reads the question together with each candidate chunk and scores how well the chunk answers it. Hybrid search hands over up to 8 candidates. The reranker reorders them, drops any scoring below -6 (a logit; around -11 means unrelated), and keeps the top 4. Context expansion then runs on the reranked list.

The model (about 90 MB) is downloaded on first use. To keep a local copy in the project, run:

```bash
python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2').save('models/ms-marco-MiniLM-L-6-v2')"
```

`models/` is git-ignored. If the model cannot be loaded, the app prints a notice and uses the hybrid ranking alone. Set `ENABLE_RERANKING = False` in `reranker.py` to turn reranking off.

`python evaluation/evaluate_reranking.py [--details]` compares retrieval with and without reranking using the chunk-level labels in `evaluation/rerank_relevance_labels.json`. See `RERANKING_EVALUATION.md` for the results.

## Query Classification

Before retrieval, the assistant classifies each question into one of three categories:

1. DOCUMENT_RELATED
2. FOLLOW_UP
3. GENERAL_OR_UNRELATED

The routing is intentionally explicit:

- DOCUMENT_RELATED → document retrieval → hybrid search → grounded answer
- FOLLOW_UP → conversation history + resolved question → document retrieval → grounded answer
- GENERAL_OR_UNRELATED → no document retrieval → grounded fallback response

This happens before any embedding or vector search for unrelated requests, so off-topic questions do not trigger unnecessary retrieval.

Example:

- User: What is RAG?
- Classification: DOCUMENT_RELATED
- User: How is it different from keyword search?
- Classification: FOLLOW_UP, using recent conversation history to resolve "it"
- User: What is the capital of France?
- Classification: GENERAL_OR_UNRELATED, returning the grounded fallback without retrieval

## Conversation Memory

The assistant now keeps a short-term memory of the most recent user/assistant exchanges while the app is running. It uses a bounded deque of up to five turns, so follow-up questions can be answered with context from the recent conversation without changing the retrieval pipeline.

Example:

- User: What is RAG?
- Assistant: RAG combines retrieval with generation.
- User: How does it work?

The second answer can use the recent exchange to interpret "it" more accurately while still relying on the same retrieved documents.

## Evaluation

The project includes a small repeatable evaluation suite to check grounded retrieval and answers against the documents currently indexed. It contains 12 cases: direct document questions, multi-turn follow-up questions that replay conversation history, and no-information questions that must be rejected rather than answered from general knowledge.

Run the evaluation after ingesting the documents and starting Ollama:

```bash
python evaluation/evaluate_rag.py
```

The runner uses the normal retrieval and answer-generation functions, then reports source retrieval, required answer-keyword coverage, and whether unsupported questions received the application's grounded fallback. Its summary is designed for demonstrations:

```text
RAG EVALUATION RESULTS
Total tests: 12
Passed: 10
Failed: 2
Pass rate: 83.3%
```

### Unified evaluation report

`python evaluation/evaluate_all.py [--with-generation] [--details] [--json results.json]` runs the main evaluation cases and the probe questions through the real retrieval pipeline (hybrid search, reranking, and context expansion, exactly as the app uses it) and prints one consolidated report covering:

- **precision / recall** -- share of retrieved passages from the expected source, and whether it was retrieved at all (built on the same methodology as `evaluate_retrieval.py`)
- **faithfulness** -- with `--with-generation`, a real answer is generated for each question and scored `SUPPORTED` / `PARTIALLY_SUPPORTED` / `UNSUPPORTED` against the retrieved context using `check_faithfulness` (see Faithfulness verification above); a row where context was retrieved but the model still fell back to the no-information response is flagged separately as `generation_failed`, since that usually means Ollama is unreachable rather than a genuine no-information case
- **latency** -- mean retrieval time always, mean generation time with `--with-generation`

Without `--with-generation` it only exercises retrieval (no Ollama needed, fast). This is the single command to check overall pipeline health; `evaluate_retrieval.py`, `evaluate_reranking.py`, and `evaluate_faithfulness.py` remain available for the deeper, single-purpose comparisons they were built for (reranking before/after, the faithfulness checker's own calibration, etc.).

## Out-of-Scope Question Handling

Vector search can return nearby chunks even when the documents do not contain an answer. The assistant therefore treats hybrid retrieval as a candidate set, checks that the selected chunks cover the question's material terms (including named entities), and only then calls Ollama. If the evidence is insufficient, it returns:

```text
I could not find that information in the provided documents.
```

Conversation history can resolve references such as `it` or `which one`, but it is never used as factual evidence. The evaluation suite includes unsupported questions with no matches as well as questions with lexical or semantic neighbours, ensuring the assistant rejects unsupported answers instead of attributing unrelated sources.
