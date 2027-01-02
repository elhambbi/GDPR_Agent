# GDPR RAG-based AI Agent

A self-correcting, **agentic RAG** assistant over the full text of the GDPR (99 articles,
173 recitals), built with **LangGraph**, a **FastMCP** tool server, **hybrid retrieval**, a **RAGAS evaluation pipeline**, and **Langfuse tracing** (see [Resources](#resources)).

It runs entirely locally (Ollama, pgvector); no cloud account or API key is needed.


> This is a prototype for demonstrating a RAG-based agent architecture; production cases require a different, optimized setup such as more powerful LLMs, `vLLM`, GPU support, Cloud infrastructure, etc.

> Answers are grounded in the GDPR text and are **not legal advice**.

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
    S["summarize_history"] --> A["load_turn"]
    A --> K["condense_question"]
    K --> B{"route_question"}
    B -->|direct| G["generate"]
    B -->|vectorstore| C["retrieve: MCP search + exact lookup"]
    C --> D{"grade_documents"}
    D -->|relevant docs or retries exhausted| G
    D -->|no relevant docs| E["rewrite_query"]
    E --> C
    G --> H{"grade_hallucination"}
    H -->|grounded or retries exhausted| I{"grade_answer_relevance"}
    H -->|ungrounded| E
    I -->|relevant or retries exhausted| J["finalize + cite"]
    I -->|off-topic| E
```

Details, edge cases and design trade-offs: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Tech stack

| Area | Used |
|---|---|
| Agent | LangGraph (state machine, Postgres checkpointer for memory), LangChain |
| LLM | Ollama: `qwen3:1.7b` for the agent and RAGAS judge by default, via `langchain-ollama` |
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

On Apple Silicon, `make up` uses native Ollama and GPU acceleration; elsewhere, it uses the Ollama
container. The first run downloads the configured Ollama model(s) (about 1.4 GB for the default
shared model) and the GDPR text (not stored in git), then embeds it, which takes a few minutes
(`make logs SERVICES="model-pull ingest"` shows progress); later runs start in seconds. Then
open **http://localhost:8000** to chat, or call the API (docs at `/docs`):

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "demo", "message": "What does Article 17 say about erasure?"}'
```

`make help` lists all commands (stop, logs, health, tests, eval, ...).

## Evaluation metrics

`make eval` runs the 10-question golden set and reports two deterministic metrics plus four
RAGAS metrics scored by a local judge model:

| Type | Metric | What it measures |
|---|---|---|
| **Deterministic** | Citation recall | Fraction of expected citations that appear in the answer. |
| **Deterministic** | Retrieval hit rate | Fraction of questions where retrieval found at least one expected citation; isolates retrieval quality from answer generation. |
| **LLM-as-judge (RAGAS)** | Faithfulness | Whether the answer's claims are supported by the retrieved context. |
| **LLM-as-judge (RAGAS)** | Response groundedness | How well the response is supported by retrieved contexts, judged from two independent ratings. |
| **LLM-as-judge (RAGAS)** | Response relevancy | Whether the answer addresses the question. |
| **LLM-as-judge (RAGAS)** | Context precision | Whether the retrieved passages are useful for answering the question. |

RAGAS uses the same local Ollama model as the agent (`qwen3:1.7b`) by default; set
`OLLAMA_JUDGE_MODEL` to override it. Evaluation needs no external API. The metrics are
reference-free; the golden set's `reference_answer` is not used. See
[docs/EVALUATION.md](docs/EVALUATION.md) for how to run the evaluation and interpret its report.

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

## Possible improvements

- Add stemming or synonym/query expansion for GDPR terms.
- Boost exact article, recital, and legal identifier matches.
- Tune BM25 and hybrid retrieval parameters against the golden set.

## Resources

- [GDPR corpus](https://github.com/xerj-org/corpus-eurlex-core)
- [Qwen3](https://ollama.com/library/qwen3)
- [BGE-small-en-v1.5 embeddings](https://huggingface.co/BAAI/bge-small-en-v1.5)
- [MS MARCO MiniLM reranker](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2)
- [BM25 (`rank-bm25`)](https://github.com/dorianbrown/rank_bm25)
- [RAGAS documentation](https://docs.ragas.io/en/stable/)
- [RAGAS Response Groundedness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/nvidia_metrics/#response-groundedness)
- [RAGAS GitHub repository](https://github.com/explodinggradients/ragas)
- [LangChain RecursiveCharacterTextSplitter](https://docs.langchain.com/oss/python/integrations/splitters/recursive_text_splitter)
- [LangGraph Postgres checkpoint schema and migrations](https://github.com/langchain-ai/langgraph/blob/main/libs/checkpoint-postgres/langgraph/checkpoint/postgres/base.py)
- [pgvector](https://github.com/pgvector/pgvector)

## Example

![GDPR Assistant chat example](chat_example.png)
