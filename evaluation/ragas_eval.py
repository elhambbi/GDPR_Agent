"""RAGAS metrics judged by the local model."""

import asyncio
import logging
import math
import time
from typing import Protocol

from datasets import Dataset
from openai import AsyncOpenAI
from ragas import aevaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper, llm_factory
from ragas.metrics import Faithfulness, LLMContextPrecisionWithoutReference, ResponseRelevancy
from ragas.metrics.collections import ResponseGroundedness
from ragas.metrics.result import MetricResult
from ragas.run_config import RunConfig

from app.config import get_settings
from app.llm import build_llm
from app.retrieval.vectorstore import get_embeddings

logger = logging.getLogger(__name__)


class _GroundednessScorer(Protocol):
    async def ascore(self, response: str, retrieved_contexts: list[str]) -> MetricResult: ...


async def _score_response_groundedness(
    records: list[dict],
    scorer: _GroundednessScorer
) -> tuple[float, int]:
    semaphore = asyncio.Semaphore(2)  # two questions to score concurrently

    async def score(index: int, record: dict) -> float:
        async with semaphore:
            started = time.perf_counter()
            logger.info("RAGAS response_groundedness %d/%d started", index, len(records))
            try:
                result = await scorer.ascore(
                    response=record["answer"],
                    retrieved_contexts=record["contexts"],
                )
            except Exception:
                logger.exception(
                    "RAGAS response_groundedness %d/%d failed after %.1fs",
                    index,
                    len(records),
                    time.perf_counter() - started,
                )
                raise
            logger.info(
                "RAGAS response_groundedness %d/%d finished in %.1fs (score=%s)",
                index,
                len(records),
                time.perf_counter() - started,
                result.value,
            )
            return result.value

    values = await asyncio.gather(
        *(score(index, record) for index, record in enumerate(records, start=1))
    )
    valid_scores = [value for value in values if math.isfinite(value)]
    mean = sum(valid_scores) / len(valid_scores) if valid_scores else float("nan")
    return mean, len(valid_scores)


async def run_ragas(records: list[dict]) -> tuple[dict, dict]:
    """`records`: list of {"question": str, "answer": str, "contexts": list[str]}.
    Returns (mean of each metric, number of records actually scored per metric)."""
    logger.info("RAGAS: preparing dataset for %d questions", len(records))
    dataset = Dataset.from_dict(
        {
            "user_input": [r["question"] for r in records],
            "response": [r["answer"] for r in records],
            "retrieved_contexts": [r["contexts"] for r in records],
        }
    )
    settings = get_settings()
    logger.info("RAGAS: initializing judge model %s", settings.ollama_judge_model)
    judge_llm = LangchainLLMWrapper(build_llm(model=settings.ollama_judge_model))
    logger.info("RAGAS: loading embedding model %s", settings.embedding_model)
    embeddings_started = time.perf_counter()
    judge_embeddings = LangchainEmbeddingsWrapper(get_embeddings())
    logger.info(
        "RAGAS: embedding model ready in %.1fs",
        time.perf_counter() - embeddings_started,
    )

    metric_specs = [
        ("faithfulness", Faithfulness()),
        ("response_relevancy", ResponseRelevancy()),
        ("context_precision", LLMContextPrecisionWithoutReference()),
    ]
    means = {}
    counts = {}
    for metric_name, metric in metric_specs:
        metric_started = time.perf_counter()
        logger.info("RAGAS metric %s: scoring %d questions", metric_name, len(records))
        result = await aevaluate(
            dataset,
            metrics=[metric],
            llm=judge_llm,
            embeddings=judge_embeddings,
            raise_exceptions=False,
            # Keep concurrency low because one local Ollama model serves these requests.
            run_config=RunConfig(max_workers=2, timeout=600),
        )
        scores = result.to_pandas().select_dtypes("number")
        metric_means = scores.mean().to_dict()
        metric_counts = scores.count().to_dict()
        means.update(metric_means)
        counts.update(metric_counts)
        logger.info(
            "RAGAS metric %s: finished in %.1fs; means=%s; scored=%s",
            metric_name,
            time.perf_counter() - metric_started,
            metric_means,
            metric_counts,
        )

    client = AsyncOpenAI(
        base_url=f"{settings.ollama_base_url.rstrip('/')}/v1",
        api_key="ollama",
        timeout=600,
    )
    try:
        logger.info("RAGAS metric response_groundedness: scoring %d questions", len(records))
        groundedness_scorer = ResponseGroundedness(
            llm=llm_factory(
                settings.ollama_judge_model,
                client=client,
                temperature=0.0,
            )
        )
        means["response_groundedness"], counts["response_groundedness"] = (
            await _score_response_groundedness(records, groundedness_scorer)
        )
    finally:
        await client.close()

    logger.info("RAGAS: all metrics complete")
    return means, counts
