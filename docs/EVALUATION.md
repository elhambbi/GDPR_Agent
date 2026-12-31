# Evaluation

```bash
make up      # the stack must be running (rebuilt after code changes)
make eval    # runs inside the api image; progress shows in the terminal
```

`make eval` runs `evaluation/run_eval.py` inside the `api` container, so it reaches Ollama,
Postgres and MCP on the compose network; `evaluation/results/` is mounted back to your machine.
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

The RAGAS metrics use the separate local Ollama judge configured by `OLLAMA_JUDGE_MODEL`
(`gemma3:1b` by default); the agent continues to use `OLLAMA_MODEL` (`qwen3:1.7b` by default).
No external API is needed. The metrics are reference-free: the golden set's `reference_answer`
field is not used yet. Response groundedness uses two independent ratings from the configured
judge model per question.

The summary is printed, and the full report (per-question answers and scores) is saved to
`evaluation/results/run-<timestamp>.json`. No numbers are stored in the repo; your report has the
real ones for your hardware and model.

## Run time and reliability

- **Time:** expect tens of minutes on CPU (an estimate). Answering takes as long as 10 chat turns;
  RAGAS then makes many more model calls per question and is the slow part (`##### scoring with
  RAGAS` in the log). Response groundedness adds two judge calls per question. The model is
  unloaded from RAM when the run ends.
- **Timeouts:** RAGAS runs with 2 workers and a 600 s timeout, so a single local model isn't
  flooded. A call that still fails (`TimeoutError` in the log) is left out of that metric's mean,
  so check `ragas_scored` in the report to see how many questions each score is based on.
- **Noise:** a 1B judge can be noisy. Use the RAGAS scores as a trend between runs and the
  deterministic metrics as hard numbers. Ten questions is a small sample, so one answer moves a
  score by 10 points.
