"""RAGAS metrics (faithfulness, relevancy, context precision), judged by the local model."""

from datasets import Dataset
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, LLMContextPrecisionWithoutReference, ResponseRelevancy
from ragas.run_config import RunConfig

from app.llm import build_llm
from app.retrieval.vectorstore import get_embeddings


def run_ragas(records: list[dict]) -> tuple[dict, dict]:
    """`records`: list of {"question": str, "answer": str, "contexts": list[str]}.
    Returns (mean of each metric, number of records actually scored per metric)."""
    dataset = Dataset.from_dict(
        {
            "user_input": [r["question"] for r in records],
            "response": [r["answer"] for r in records],
            "retrieved_contexts": [r["contexts"] for r in records],
        }
    )
    judge_llm = LangchainLLMWrapper(build_llm())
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
    return scores.mean().to_dict(), scores.count().to_dict()
