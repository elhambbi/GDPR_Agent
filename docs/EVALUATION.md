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
| LLM-judged (RAGAS) | response relevancy | The answer addresses the question | Yes |
| LLM-judged (RAGAS) | context precision | The retrieved passages were useful | Yes |

The RAGAS metrics are judged by the same local model, so no external API is needed, and they are
reference-free: the golden set's `reference_answer` field is not used yet.

The summary is printed, and the full report (per-question answers and scores) is saved to
`evaluation/results/run-<timestamp>.json`. No numbers are stored in the repo; your report has the
real ones for your hardware and model.

## Run time and reliability

- **Time:** expect tens of minutes on CPU (an estimate). Answering takes as long as 10 chat turns;
  RAGAS then makes many more model calls per question and is the slow part (`##### scoring with
  RAGAS` in the log). The model is unloaded from RAM when the run ends.
- **Timeouts:** RAGAS runs with 2 workers and a 600 s timeout, so a single local model isn't
  flooded. A call that still fails (`TimeoutError` in the log) is left out of that metric's mean,
  so check `ragas_scored` in the report to see how many questions each score is based on.
- **Noise:** a 1.7B judge is noisy. Use the RAGAS scores as a trend between runs and the
  deterministic metrics as hard numbers. Ten questions is a small sample, so one answer moves a
  score by 10 points.
