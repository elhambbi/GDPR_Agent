# Usage

How to run, operate and configure the project. Overview: [README](../README.md).

## Commands

`make help` lists everything. `make up` creates `.env` from `.env.example` if missing.

| Command | What it does |
|---|---|
| `make up` | Build and start everything. On Apple Silicon, uses native Ollama; elsewhere, the Ollama container. |
| `make dev` | Like `up`, but `./app` is mounted and the API reloads on save (no rebuild). |
| `make stop` / `make down` | Stop, keeping data / also remove containers, keeping data. |
| `make reset` | Remove containers and Docker data; native Ollama models remain on the host. |
| `make ps` | Service status. `model-pull` and `ingest` show `exited (0)` once done. |
| `make health` | API status and number of indexed chunks. |
| `make logs` | Follow API + MCP logs (one line per graph step); use `SERVICES=ollama` for container-mode Ollama logs. |
| `make stats` | CPU/memory per container and host memory. |
| `make models` / `make model-rm MODEL=<name>` | List Ollama models (disk and RAM) / delete one. |
| `make unload` | Unload all Ollama models from RAM now. |
| `make ingest` | Force re-indexing of the corpus (only needed if you change it). |
| `make test` / `make lint` | Unit tests (no services needed) / ruff. Needs `uv sync --extra dev` once. |
| `make integration` | Vector store test; needs `docker compose up -d postgres`. |
| `make eval` | Score the agent on the golden set (see [EVALUATION.md](EVALUATION.md)); needs `make up` first. |
| `make chats` | List saved conversations: thread id, saved steps, last activity. |
| `make prune-chats DAYS=30` | Delete conversations idle for more than 30 days. |
| `make clear-chats` | Delete all conversations (the indexed corpus is kept). |
| `make psql` | Open a SQL shell. Any SQL client works too: `localhost:5432`, database and user `gdpr_rag`, password `POSTGRES_PASSWORD` (default `change-me`). |

On Apple Silicon, Make defaults to native Ollama so inference can use Apple GPU acceleration. The
native Ollama app must be running and version 0.6.7 or newer for the default Qwen 3 model;
`make up` pulls both configured models into it. Use
`NATIVE_OLLAMA=0 make up` and `NATIVE_OLLAMA=0 make eval` to use the containerized Ollama instead.
The native app's model cache is separate from Docker's. `make models`, `make unload`, and
`make model-rm MODEL=<name>` target whichever Ollama mode Make selected.

To change the agent model, set `OLLAMA_MODEL` in `.env`; to change the RAGAS judge, set
`OLLAMA_JUDGE_MODEL`. Run `make up` to pull either model if missing. The default judge
is the same as the agent (`qwen3:1.7b`); override it only if you want a different evaluation model.

### Saved conversations

History is stored in the `gdpr_rag` Postgres database (tables `checkpoints`, `checkpoint_blobs`,
`checkpoint_writes`, created by LangGraph) and stays until you delete it; restarting does not remove
it. Message contents are binary (msgpack), so SQL shows ids and timestamps, not readable text.

### Troubleshooting

**Memory stays high after a chat or an eval?** Ollama keeps the model and its prompt cache in RAM
after a request. `make unload` frees it immediately; `make eval` does this at the end.

**Chat returns a 500 with `llama-server process has terminated: signal: killed`?** The host
ran out of memory. Check `make stats`, close other apps, or use a smaller model.

## Configuration

All optional, in `.env` (see `.env.example`): the model, retrieval settings, and
**Langfuse tracing**: create a free project at https://cloud.langfuse.com and set
`LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`; tracing turns on when both are set.
Chat turns sharing a thread ID are grouped into one Langfuse session. LangGraph records the
workflow steps, and MCP calls appear under their actual tool names (`search_gdpr`, `get_article`,
or `get_recital`) with their inputs and outputs.

## MCP server

A read-only GDPR MCP server (tools `get_article`, `get_recital`, `search_gdpr`) is published
at `http://localhost:8001/mcp`. In VS Code, add it to `.vscode/mcp.json`:

```json
{ "servers": { "gdpr": { "type": "http", "url": "http://localhost:8001/mcp" } } }
```
