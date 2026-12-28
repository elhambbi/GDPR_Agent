# GDPR RAG Agent

A self-correcting, **agentic RAG** assistant over the full text of the GDPR (99 articles,
173 recitals), built with **LangGraph**, a **FastMCP** tool server and **hybrid retrieval**.
It runs entirely locally (Ollama, pgvector); no cloud account or API key is needed.

> Demo project. Answers come from the regulation's text and are **not legal advice**.

## RAG pipeline

| Stage | Components |
|---|---|
| **Index** | Downloads the GDPR, chunks articles and recitals, stores embeddings in pgvector and text in a BM25 index. |
| **Retrieve** | The agent calls MCP `search_gdpr` for hybrid vector + BM25 search, Reciprocal Rank Fusion and cross-encoder reranking. Named articles/recitals also use exact MCP lookups. |
| **Answer** | LangGraph grades passages, generates a cited answer, checks grounding and relevance, and rewrites/retries within a shared limit. |
| **State** | Postgres checkpoints conversations by thread; optional Langfuse tracing groups turns into sessions. |

## Agent flow

```mermaid
flowchart TD
    S[summarize_history] --> A[load_turn]
    A --> K[condense_question]
    K --> B{route_question}
    B -- direct --> G[generate]
    B -- vectorstore --> C[retrieve<br/>MCP search + exact lookup]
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
