# Evaluation

```bash
make up      # the stack must be running (rebuilt after code changes)
make eval    # runs inside the api image; progress shows in the terminal
```

`make eval` runs `evaluation/run_eval.py` inside the `api` container, so it reaches Ollama,
Postgres and MCP on the compose network; `evaluation/results/` is mounted back to your machine.
The logs show each golden-set question and agent-node duration, embedding-model initialization,
each RAGAS metric's start/completion and scored count, and each response-groundedness question.
It sends the 10 questions in `evaluation/golden_set.jsonl` (`single_hop`, `multi_hop`,
`out_of_scope`, `direct`) through the real agent, each as a fresh conversation, and scores them:

| Kind | Metric | Meaning | LLM needed? |
|---|---|---|---|
| Deterministic | citation recall | Share of expected citations present in the answer | No |
| Deterministic | retrieval hit rate | An expected citation was among the retrieved passages (isolates retrieval from generation) | No |
| LLM-judged (RAGAS) | faithfulness | Claims in the answer are supported by the retrieved text | Yes |
| LLM-judged (RAGAS) | response groundedness | How well the response is supported by retrieved contexts; two independent ratings | Yes |
| LLM-judged (RAGAS) | response relevancy | The answer addresses the question | Yes |
| LLM-judged (RAGAS) | context precision | The retrieved passages were useful | Yes |

The RAGAS metrics use the local Ollama model configured by `OLLAMA_JUDGE_MODEL` (`qwen3:1.7b`
by default, the same as the agent). Set it separately to use another judge. No external API is
needed. The metrics are reference-free: the golden set's `reference_answer` field is not used yet.
Response groundedness uses two independent ratings from the configured judge model per question.

The summary is printed, and the full report (per-question answers and scores) is saved to
`evaluation/results/run-<timestamp>.json`. No numbers are stored in the repo; your report has the
real ones for your hardware and model.

## Run time and reliability

- **Time:** answering takes as long as 10 chat turns; RAGAS then makes many more model calls per
  question and is the slow part. On Apple Silicon, Ollama judge inference uses the host GPU, but
  Hugging Face embeddings still run on CPU inside the API container. Response groundedness adds two
  judge ratings per question. The models are unloaded from RAM when the run ends.
- **Hugging Face warning:** the unauthenticated-request warning only indicates lower Hub rate limits.
  It is not an evaluation error if model loading completes; setting `HF_TOKEN` in `.env` is optional.
- **Timeouts:** RAGAS runs with 2 workers and a 600 s timeout, so a single local model isn't
  flooded. A call that still fails (`TimeoutError` in the log) is left out of that metric's mean,
  so check `ragas_scored` in the report to see how many questions each score is based on.
- **Noise:** a 1B judge can be noisy. Use the RAGAS scores as a trend between runs and the
  deterministic metrics as hard numbers. Ten questions is a small sample, so one answer moves a
  score by 10 points.
