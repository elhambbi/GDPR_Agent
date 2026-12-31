"""RAGAS metrics judged by the local model."""

import asyncio
import math
from typing import Protocol

from datasets import Dataset
from openai import AsyncOpenAI
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper, llm_factory
from ragas.metrics import Faithfulness, LLMContextPrecisionWithoutReference, ResponseRelevancy
from ragas.metrics.collections import ResponseGroundedness
from ragas.metrics.result import MetricResult
from ragas.run_config import RunConfig

from app.config import get_settings
from app.llm import build_llm
from app.retrieval.vectorstore import get_embeddings


class _GroundednessScorer(Protocol):
    async def ascore(self, response: str, retrieved_contexts: list[str]) -> MetricResult: ...


async def _score_response_groundedness(
    records: list[dict],
    scorer: _GroundednessScorer
) -> tuple[float, int]:
    semaphore = asyncio.Semaphore(2)  # two questions to score concurrently

    async def score(record: dict) -> float:
        async with semaphore:
            result = await scorer.ascore(
                response=record["answer"],
                retrieved_contexts=record["contexts"],
            )
            return result.value

    values = await asyncio.gather(*(score(record) for record in records))
    valid_scores = [value for value in values if math.isfinite(value)]
    mean = sum(valid_scores) / len(valid_scores) if valid_scores else float("nan")
    return mean, len(valid_scores)


async def run_ragas(records: list[dict]) -> tuple[dict, dict]:
    """`records`: list of {"question": str, "answer": str, "contexts": list[str]}.
    Returns (mean of each metric, number of records actually scored per metric)."""
    dataset = Dataset.from_dict(
        {
            "user_input": [r["question"] for r in records],
            "response": [r["answer"] for r in records],
            "retrieved_contexts": [r["contexts"] for r in records],
        }
    )
    settings = get_settings()
    judge_llm = LangchainLLMWrapper(build_llm(model=settings.ollama_judge_model))
    judge_embeddings = LangchainEmbeddingsWrapper(get_embeddings())
    result = evaluate(
        dataset,
        metrics=[Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithoutReference()],
        llm=judge_llm,
        embeddings=judge_embeddings,
        raise_exceptions=False,
        # One local model serves all requests, so few workers; with the default 16 the
        # requests queue up in Ollama and most hit the 180s timeout and score NaN.
        run_config=RunConfig(max_workers=2, timeout=600),
    )
    scores = result.to_pandas().select_dtypes("number")
    means = scores.mean().to_dict()
    counts = scores.count().to_dict()

    client = AsyncOpenAI(
        base_url=f"{settings.ollama_base_url.rstrip('/')}/v1",
        api_key="ollama",
        timeout=600,
    )
    try:
        groundedness_scorer = ResponseGroundedness(
            llm=llm_factory(settings.ollama_judge_model, client=client)
        )
        means["response_groundedness"], counts["response_groundedness"] = (
            await _score_response_groundedness(records, groundedness_scorer)
        )
    finally:
        await client.close()

    return means, counts
