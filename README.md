# GDPR RAG Agent

A self-correcting, **agentic RAG** assistant over the full text of the GDPR (99 articles,
173 recitals), built with **LangGraph**, a **FastMCP** tool server and **hybrid retrieval**.
It runs entirely locally (Ollama, pgvector); no cloud account or API key is needed.

> Demo project. Answers come from the regulation's text and are **not legal advice**.

## What this project demonstrates

| Skill | Where |
|---|---|
| **Agentic RAG** | A LangGraph state machine summarizes long history, makes follow-ups standalone, routes each question, grades the retrieved passages, checks its own answer for hallucination and relevance, and rewrites the query and retries. One counter bounds every loop. |
| **MCP** | A FastMCP server exposes the corpus as read-only tools (`get_article`, `get_recital`, `search_gdpr`). The agent is a real MCP client: named provisions ("What does Article 17 say?") are fetched through it. Any MCP client (e.g. VS Code) can use it too. |
| **RAG engineering** | Hybrid retrieval: vector search + BM25 merged with Reciprocal Rank Fusion, then cross-encoder reranking. Structured (Pydantic) output drives routing and grading. |
| **Evaluation** | `make eval` scores the agent on a golden set with deterministic metrics (citation recall, retrieval hit rate) and LLM-judged RAGAS metrics. |
| **Observability** | Per-step console logs with timings, plus optional Langfuse tracing. |
| **Engineering** | One-command Docker Compose stack (`make up`), Postgres for vectors and conversation memory, unit tests with a stubbed LLM, ruff and GitHub Actions CI. |

## How it works

```mermaid
flowchart TD
    S[summarize_history] --> A[load_turn]
    A --> K[condense_question]
    K --> B{route_question}
    B -- direct --> G[generate]
    B -- vectorstore --> C[retrieve<br/>MCP lookup + vector + BM25 + RRF + rerank]
    C --> D{grade_documents}
    D -- relevant docs<br/>or retries exhausted --> G
    D -- no relevant docs --> E[rewrite_query]
    E --> C
    G --> H{grade_hallucination}
    H -- grounded<br/>or retries exhausted --> I{grade_answer_relevance}
    H -- ungrounded --> E
    I -- relevant<br/>or retries exhausted --> J[finalize + cite]
    I -- off-topic --> E
```

1. **Prepare**: long conversations are summarized once they pass a token threshold, and a
   follow-up like "and its exceptions?" is rewritten into a standalone question.
2. **Route**: greetings are answered directly; GDPR questions go to retrieval.
3. **Retrieve**: any named "Article N" / "Recital N" is fetched exactly via MCP; the
   question also runs through hybrid search (top 8 vector + top 8 BM25, fused with RRF,
   reranked to the best 4).
4. **Grade**: the LLM drops irrelevant passages; if none are left, it rewrites the query and
   retries.
5. **Generate**: answers from the retrieved text only, citing sources like `[GDPR Art. 6]`.
6. **Verify**: the answer is checked for grounding and relevance; failures trigger a rewrite
   and another pass, up to `MAX_RETRIEVAL_RETRIES` (default 2), then the last answer is returned.

Details, edge cases and design trade-offs: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Tech stack

| Area | Used |
|---|---|
| Agent | LangGraph (state machine, Postgres checkpointer for memory), LangChain |
| LLM | Ollama, `qwen3:1.7b`, via `langchain-ollama` |
| Retrieval | pgvector (`langchain-postgres`), `rank-bm25`, `sentence-transformers` (`bge-small-en-v1.5` embeddings, `ms-marco-MiniLM-L-6-v2` reranker) |
| MCP | FastMCP |
| Serving | FastAPI, a one-file chat page |
| Evaluation / tracing | RAGAS, Langfuse |
| Infra / tooling | Docker Compose, Makefile, uv, pytest, ruff, GitHub Actions |

## Quickstart

Requires Docker with Compose, and `make`.

```bash
make up
```

The first run downloads the model (~1.4 GB) and the GDPR text (not stored in git), then embeds
it, which takes a few minutes (`make logs SERVICES="model-pull ingest"` shows progress); later runs start in seconds. Then
open **http://localhost:8000** to chat, or call the API (docs at `/docs`):

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "demo", "message": "What does Article 17 say about erasure?"}'
```

`make help` lists all commands (stop, logs, health, tests, eval, ...).

## Documentation

| | |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Components, request flow, graph, retrieval, MCP, failure modes, design decisions |
| [docs/USAGE.md](docs/USAGE.md) | All commands, configuration, using the MCP server from your own client, troubleshooting |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Running the evaluation and reading the metrics |

## Project layout

```
app/
  api.py           FastAPI: /chat, chat page, /health
  agent/           graph, edges, nodes, history, prompts, state, Postgres memory
  retrieval/       vector store, BM25 index, hybrid search + rerank
  ingestion/       corpus loader, chunking, indexing
  tools/           GDPR lookup functions and the agent's MCP client
  mcp_server.py    FastMCP server
  llm.py, config.py, observability.py, logging_utils.py
data/knowledge_base/gdpr/   the corpus, downloaded on first run (source and licence: SOURCE.md)
evaluation/        golden set, metrics, RAGAS runner
tests/
```

## Limitations

Small local models sometimes misgrade or mis-cite; the self-check loop reduces this but does
not remove it, so run `make eval` and trust your own numbers. The corpus is the GDPR only
(not e.g. the EU AI Act). The GDPR text is reused under the EU reuse policy, with attribution
in [SOURCE.md](data/knowledge_base/gdpr/SOURCE.md). Not legal advice.
