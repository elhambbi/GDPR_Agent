# Architecture

This document explains how the pieces fit together and why. For setup and commands see the
[README](../README.md).

## System overview

```mermaid
flowchart LR
    U[Browser / curl] -->|HTTP| API[FastAPI :8000]
    API --> Graph[LangGraph agent]
    Graph -->|LLM calls| LLM[Ollama]
    Graph -->|checkpoints| PG[(Postgres)]
    Graph -->|search_gdpr / exact lookups| MCP[FastMCP server :8001]
    MCP -->|vector search| VS[(pgvector)]
    MCP -->|keyword search| BM25[(BM25 file)]
    Graph -. traces .-> LF[Langfuse Cloud]
    VS --- PG
    Ingest[ingest job] --> VS
    Ingest --> BM25
    Ext[Other MCP clients] --> MCP
    Eval[make eval] --> Graph
```

| Service (compose) | Role |
|---|---|
| `postgres` | pgvector chunks **and** LangGraph conversation checkpoints (one instance). |
| `ollama` | Serves the LLM; the model stays loaded 10 minutes after the last request (`OLLAMA_KEEP_ALIVE`). |
| `model-pull` | One-shot: pulls `OLLAMA_MODEL` and `OLLAMA_JUDGE_MODEL` if missing, then exits. |
| `ingest` | One-shot: downloads the corpus if missing, indexes it unless already indexed, then exits. |
| `mcp` | FastMCP server over the corpus files and hybrid search. |
| `api` | FastAPI app and chat page. Starts only after `postgres`, `mcp`, `ingest` and `model-pull` are ready. |

`api`, `mcp` and `ingest` run the same image (`gdpr-rag-agent`). Embedding and reranker
models are cached in the `hf-cache` volume so they download once.

## Life of a request

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI /chat
    participant G as Graph
    participant M as MCP server
    participant L as Ollama
    participant P as Postgres
    participant V as pgvector
    participant B as BM25 index
    C->>A: thread_id, message
    A->>G: ainvoke(message, config)
    G->>P: load conversation for thread_id
    opt history over the token threshold
        G->>L: summarize older messages
    end
    opt follow-up question
        G->>L: rewrite as standalone question
    end
    G->>L: route_question
    par named provision lookup (when applicable)
        opt question names "Article N" / "Recital N"
            G->>M: get_article / get_recital
        end
    and hybrid search
        G->>M: search_gdpr(query, limit)
        M->>V: vector top-k
        M->>B: BM25 top-k
        M-->>G: RRF-fused, reranked passages
    end
    G->>L: grade each document
    G->>L: generate
    G->>L: grade_hallucination, grade_answer_relevance
    G->>P: save checkpoint
    A-->>C: answer, citations, route, grounded, attempts
```

`/chat` and the graph use async invocation, so waiting on MCP and checkpoint I/O does not block
the event loop. The synchronous model nodes run through LangGraph's worker pool; async does not
make Ollama generate faster. On a CPU the model produces roughly 10 tokens per second, so a turn
that retrieves takes tens of seconds (about 8 LLM calls: route, up to 4 document grades, generate,
2 answer checks, plus 1 per rewrite, 1 to make a follow-up standalone, and an occasional summary).

## Graph state

`app/agent/state.py`. `messages` is the saved conversation (checkpointed per `thread_id`);
everything else is per-turn, reset by `load_turn` so retry counters never leak between turns.

| Field | Meaning |
|---|---|
| `messages` | Conversation history (human and AI messages). |
| `question` | The latest user message, rewritten into a standalone question for follow-ups. |
| `rewritten_question` | Set by `rewrite_query`; later retrievals use it instead of `question`. |
| `route` | `vectorstore` or `direct`. |
| `documents` | Retrieved (then graded) passages. |
| `generation`, `citations` | The draft answer and the citation tags of its source documents. |
| `grounded`, `answer_relevant` | Results of the two answer checks. |
| `retrieval_attempts` | Number of rewrites so far. |

## The graph

`app/agent/nodes.py` holds the nodes, `app/agent/edges.py` the routing conditions and
`app/agent/graph.py` the wiring. Every node is wrapped by `logged_node` (see Logging).

| After node | Condition | Next |
|---|---|---|
| `route_question` | route is `vectorstore` | `retrieve` |
| | otherwise | `generate` |
| `grade_documents` | any relevant document, or retries exhausted | `generate` |
| | none left and retries remain | `rewrite_query` |
| `grade_hallucination` | grounded, or retries exhausted | `grade_answer_relevance` |
| | ungrounded and retries remain | `rewrite_query` |
| `grade_answer_relevance` | relevant, or retries exhausted | `finalize` |
| | off-topic and retries remain | `rewrite_query` |

`rewrite_query` always goes back to `retrieve`. "Retries exhausted" means
`retrieval_attempts >= MAX_RETRIEVAL_RETRIES` (default 2). Only `rewrite_query` increments
the counter and every edge reads it, so the three loops share one budget: a turn does at
most 2 rewrites, then answers with what it has. One shared counter is easier to reason about
and test than one per loop, at the cost of not recording why a retry happened.

**Conversation history.** `app/agent/history.py` adds two steps before routing:

- `summarize_history` runs LangChain's `SummarizationMiddleware`. Once the saved messages pass
  `HISTORY_SUMMARIZE_AT_TOKENS` (4000), the older ones are replaced by a model-written summary
  and the most recent `HISTORY_KEEP_TOKENS` (1000) stay verbatim. That keeps history, retrieved
  passages and the answer inside the context window (`NUM_CTX`, 16384) instead of being silently
  truncated by Ollama. The replacement is saved to the checkpoint, so the stored history stays
  small too. The middleware is built for `create_agent`, but its `before_model` hook only needs the
  messages, so it runs here as an ordinary graph node.
- `condense_question` rewrites a follow-up ("and the exceptions?") into a standalone question,
  because routing, retrieval and grading only see `question`, not the history. The first message
  of a conversation skips it, so it costs no model call there.

**Structured output.** Routing and grading nodes ask the model for a Pydantic object
(`RouteDecision`, `DocumentGrade`, `HallucinationGrade`, `AnswerRelevanceGrade` in
`app/agent/prompts.py`), so edges branch on typed fields, not on parsed text. This is what
keeps a 1.7B model reliable enough for the loops.

**Agent and evaluation models.** The agent uses `qwen3:1.7b` for every graph step. RAGAS uses the
separate `gemma3:1b` judge by default, so evaluation switches Ollama's loaded weights after the
agent has answered the golden-set questions. On a memory-limited CPU this adds model reload time;
it avoids using the agent model to judge itself. `reasoning=False` turns off Qwen3's hidden
"thinking" output, which otherwise dominates latency.

**Direct route.** Greetings skip retrieval. With no documents, `grade_hallucination`
returns `grounded=True` without calling the model (there is nothing to check against).

## Ingestion

`python -m app.ingestion.pipeline`, run by the `ingest` service on every `docker compose up`.

0. `download.py`: the corpus is not in git. If `data/knowledge_base/gdpr/` is missing, it is
   downloaded from a public EUR-Lex mirror, pinned to a commit so everyone gets the same text.
1. `loaders.py`: one `Document` per file in `data/knowledge_base/gdpr/` (99 articles, 173
   recitals), with metadata `doc_id`, `doc_type`, `number`, `title` and `citation`
   (`GDPR Art. 17`, `GDPR Recital 47`).
2. `chunking.py`: `RecursiveCharacterTextSplitter` (800 characters, 120 overlap). Most
   provisions fit in one chunk. Chunk ids are `<doc_id>#<start_index>`.
3. Embed with `BAAI/bge-small-en-v1.5` and store in pgvector. Row ids are UUIDv5 of the chunk
   id, so re-ingesting overwrites instead of duplicating.
4. Write every chunk to `data/bm25_index/gdpr.jsonl` for keyword search.

`is_up_to_date` skips all of this when the BM25 file and the database both already hold every
chunk, so normal starts take seconds. `make ingest` forces a rebuild.

## Retrieval

`app/retrieval/hybrid.py`, called by MCP's `search_gdpr`:

1. **Vector search**: top 8 (`RETRIEVAL_TOP_K`) from pgvector.
2. **BM25**: top 8 from `rank-bm25` over the JSONL snapshot. Embeddings miss exact terms and
   numbers; keyword search misses paraphrases, so both run.
3. **Reciprocal Rank Fusion** (`k=60`): each document scores `1/(60+rank)` per list. Only
   ranks are used, so the two score scales never need to match.
4. **Rerank**: a cross-encoder (`ms-marco-MiniLM-L-6-v2`) scores each (query, passage) pair
   and keeps the best 4 (`RERANK_TOP_N`).

For each retrieval turn, the `retrieve` node calls MCP's `search_gdpr`. It also extracts named
provisions (`extract_references` matches "Article 17", "Art. 6", "Recital 47") and fetches up
to 3 through `get_article` / `get_recital`. These independent MCP calls run concurrently.
Exact results go ahead of the search results with `exact_match=True`, so `grade_documents`
keeps them without an LLM call; they are truncated to `LOOKUP_MAX_CHARS` (3000) for the
model's context.

BM25 is a plain file rather than a Postgres feature on purpose: at 691 chunks it is simple
to build, test and reason about; it would not scale to a huge corpus.

## MCP

`app/mcp_server.py` (FastMCP, streamable HTTP at `:8001/mcp`) exposes three read-only tools,
annotated as such, with validated inputs:

| Tool | Input | Returns |
|---|---|---|
| `get_article` | number 1-99 | text, title, citation |
| `get_recital` | number 1-173 | text, citation |
| `search_gdpr` | query (3-500 chars), limit 1-8 | hybrid search passages |

The logic lives in `app/tools/gdpr.py`; `app/tools/client.py` is the agent's client. The agent
uses `search_gdpr` for every retrieval and `get_article` / `get_recital` for named provisions.
External clients (e.g. VS Code) can use the same read-only tools. The MCP server is required.

A provision number that doesn't exist (e.g. "Article 500") makes the tool return an error;
the client logs it and continues with the other results.

**Middleware.** LangChain agent middleware hooks into `create_agent`'s model-driven tool loop. This
project is an explicit `StateGraph` of workflow steps, so middleware isn't attached to it
automatically. The one piece that fits, history summarization, reuses `SummarizationMiddleware`
as a graph node (see "Conversation history"); the retry bound and per-node logging cover the
rest.

## Memory

`app/agent/checkpointer.py` uses LangGraph's `AsyncPostgresSaver` (a small async connection pool).
Conversations are isolated by `thread_id`; the chat page generates one per browser tab. Tables are
created on first use. History is summarized when it grows (see "Conversation history").
`make eval` builds the graph without a checkpointer, so each eval question is a fresh conversation.

## Logging and tracing

**Console**: `logged_node` in `app/logging_utils.py` logs node start and duration, or the full
traceback if the node fails. `/chat` adds a start line and a total-time line. Follow it with
`make logs`; `LOG_LEVEL` changes verbosity.

**Langfuse** (optional): when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are both set,
`trace_config()` in `app/observability.py` adds Langfuse's LangChain callback to every graph
run, giving a trace per request grouped into a session by `thread_id`. MCP calls appear once
under their tool names with inputs and outputs. Eval runs appear too, with `eval-` thread ids.

## Configuration

`app/config.py` (pydantic-settings; values from the environment or `.env`).

| Setting | Default | Notes |
|---|---|---|
| `OLLAMA_MODEL` | `qwen3:1.7b` | Pulled automatically if missing. |
| `OLLAMA_JUDGE_MODEL` | `gemma3:1b` | Separate RAGAS judge; pulled automatically if missing. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 800 / 120 | Character size and overlap for recursive GDPR text chunking. |
| `RETRIEVAL_TOP_K` / `RERANK_TOP_N` | 8 / 4 | Candidates per search / passages kept. |
| `MAX_RETRIEVAL_RETRIES` | 2 | The shared rewrite budget. |
| `NUM_CTX` | 16384 | Context window Ollama allocates (the model supports 32k; larger costs RAM and CPU time). |
| `HISTORY_SUMMARIZE_AT_TOKENS` / `HISTORY_KEEP_TOKENS` | 4000 / 1000 | When history is summarized, and how much recent history is kept verbatim. |
| `LOOKUP_MAX_CHARS` | 3000 | Cap per named provision. |
| `MCP_SEARCH_DEFAULT_LIMIT` | 4 | Default passages returned by MCP search when `limit` is omitted (1-8). |
| `MCP_TIMEOUT_SECONDS` | 120 | MCP call timeout; allows for cold embedding/reranker model startup. |
| `MCP_SERVER_URL` | `http://localhost:8001/mcp` | Compose points the API at `http://mcp:8001/mcp`. |
| `POSTGRES_*` | `gdpr_rag` / `change-me` | Host is `postgres` in compose. |
| `LANGFUSE_*` | empty | Tracing on when both keys are set. |

## Edge cases

| Situation | Behaviour |
|---|---|
| Greeting or small talk | Routed `direct`: no retrieval; the grounding check is skipped. |
| No relevant documents | Rewrites the query and retries; after the retry budget it answers anyway, saying the context doesn't cover it. |
| Ungrounded or off-topic answer | Rewrites and retries, within the same budget. |
| Question outside the GDPR (e.g. the AI Act) | No relevant passages are found, so the prompt makes the model say the context doesn't cover it. |
| Article or recital that doesn't exist | The MCP tool returns an error; it is logged and skipped. |
| Very long named provision | Truncated to `LOOKUP_MAX_CHARS` to fit the local model's context. |

## Failure modes

| Failure | Result |
|---|---|
| Ollama killed for lack of memory | The model call raises; `/chat` returns 500. Free RAM or use a smaller model. |
| MCP server unreachable | Retrieval questions fail with a 500; direct responses still work. |
| Postgres down | `/chat` fails on the checkpointer and vector search. |
| Model returns an invalid structured grade | The node raises and the turn fails; there is no silent default. |
| Retries exhausted without a good answer | The last draft is returned anyway; `grounded` and `retrieval_attempts` in the response show it. |

There is no automatic retry of failed model calls; a failed turn is returned to the client
as an error.

## Evaluation

`make eval` scores the agent on a golden set with deterministic citation metrics and LLM-judged
RAGAS metrics, and traces each question to Langfuse like a chat. See [EVALUATION.md](EVALUATION.md).

## Testing and CI

| Tests | What they cover |
|---|---|
| `test_graph_nodes.py` | Every node and routing condition with a stub LLM, including the bounded retries. |
| `test_hybrid.py` | RRF ordering and the BM25 index, with no model. |
| `test_history.py` | Summarization threshold and result, standalone follow-up questions. |
| `test_ingestion.py` | Loader and chunker on the real corpus; the skip-if-indexed check. |
| `test_tools.py` | Reference extraction, the MCP server in memory, the agent's MCP client. |
| `test_vectorstore_integration.py` | Add and search on a real pgvector (marked `integration`). |

`.github/workflows/ci.yml` runs ruff and the unit tests, plus the integration test against a
pgvector container. Ollama is not in CI: pulling a model on every PR is slow, so `make eval`
is manual.
