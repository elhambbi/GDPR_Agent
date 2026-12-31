"""Run the agent over golden_set.jsonl, score it (citation metrics + RAGAS) and write
evaluation/results/run-<timestamp>.json. Needs the stack running: `make eval` (runs inside
the `api` image, which can reach Ollama and Postgres)."""

import asyncio
import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.messages import HumanMessage

from app.agent.graph import build_graph
from app.logging_utils import logger, setup_logging
from app.observability import trace_config
from evaluation.metrics import citation_recall, retrieval_hit
from evaluation.ragas_eval import run_ragas

GOLDEN_SET_PATH = Path(__file__).parent / "golden_set.jsonl"
RESULTS_DIR = Path(__file__).parent / "results"


def load_golden_set() -> list[dict]:
    return [json.loads(line) for line in GOLDEN_SET_PATH.read_text().splitlines() if line.strip()]


def run() -> dict:
    return asyncio.run(_run())


async def _run() -> dict:
    setup_logging()
    graph = build_graph()  # no checkpointer: every question is a fresh conversation
    golden_set = load_golden_set()
    logger.info("Loaded %d golden-set questions; starting agent evaluation", len(golden_set))

    per_question = []
    ragas_records = []
    for n, item in enumerate(golden_set, start=1):
        logger.info("##### eval %d/%d [%s] %s", n, len(golden_set), item["category"], item["question"])
        question_started = time.perf_counter()
        config = trace_config(thread_id=f"eval-{uuid.uuid4()}")
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content=item["question"])]}, config=config
        )
        retrieved_citations = [doc.metadata.get("citation", "") for doc in result.get("documents", [])]

        per_question.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "answer": result["generation"],
                "citations": result["citations"],
                "retrieval_attempts": result["retrieval_attempts"],
                "grounded": result["grounded"],
                "citation_recall": citation_recall(
                    expected_citations=item["expected_citations"],
                    answer_citations=result["citations"],
                ),
                "retrieval_hit": retrieval_hit(
                    expected_citations=item["expected_citations"],
                    retrieved_citations=retrieved_citations,
                ),
            }
        )
        ragas_records.append(
            {
                "question": item["question"],
                "answer": result["generation"],
                "contexts": [doc.page_content for doc in result.get("documents", [])] or [""],
            }
        )
        logger.info(
            "##### eval %d/%d completed in %.1fs (retrieved %d documents)",
            n,
            len(golden_set),
            time.perf_counter() - question_started,
            len(result.get("documents", [])),
        )

    logger.info("##### starting RAGAS scoring for %d questions", len(ragas_records))
    ragas_scores, ragas_scored = await run_ragas(ragas_records)

    recalls = [q["citation_recall"] for q in per_question if q["citation_recall"] is not None]
    hits = [q["retrieval_hit"] for q in per_question if q["retrieval_hit"] is not None]
    report = {
        "run_at": datetime.now(UTC).isoformat(),
        "n_questions": len(golden_set),
        "mean_citation_recall": sum(recalls) / len(recalls) if recalls else None,
        "retrieval_hit_rate": sum(hits) / len(hits) if hits else None,
        "ragas": ragas_scores,
        "ragas_scored": f"{ragas_scored} of {len(golden_set)} questions (the rest timed out or failed)",
        "per_question": per_question,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"run-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    out_path.write_text(json.dumps(report, indent=2))
    logger.info("##### evaluation complete; results written to %s", out_path)
    print(f"Wrote {out_path}")
    print(json.dumps({k: v for k, v in report.items() if k != "per_question"}, indent=2, default=str))
    return report


if __name__ == "__main__":
    run()
