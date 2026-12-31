import math

import pandas as pd
import pytest
from ragas.metrics.result import MetricResult

import evaluation.ragas_eval as ragas_eval
from evaluation.ragas_eval import _score_response_groundedness


class StubGroundednessScorer:
    def __init__(self):
        self.calls = []

    async def ascore(self, response, retrieved_contexts):
        self.calls.append((response, retrieved_contexts))
        value = {"supported": 1.0, "partial": 0.5, "failed": math.nan}[response]
        return MetricResult(value=value)


@pytest.mark.asyncio
async def test_response_groundedness_averages_only_successful_scores():
    records = [
        {"answer": "supported", "contexts": ["context 1"]},
        {"answer": "partial", "contexts": ["context 2"]},
        {"answer": "failed", "contexts": ["context 3"]},
    ]
    scorer = StubGroundednessScorer()

    mean, scored = await _score_response_groundedness(records, scorer)

    assert mean == 0.75
    assert scored == 2
    assert sorted((response, tuple(contexts)) for response, contexts in scorer.calls) == [
        ("failed", ("context 3",)),
        ("partial", ("context 2",)),
        ("supported", ("context 1",)),
    ]


@pytest.mark.asyncio
async def test_ragas_uses_configured_judge_for_all_metrics(monkeypatch):
    calls = {}

    class Settings:
        ollama_base_url = "http://ollama:11434"
        ollama_judge_model = "gemma3:1b"

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        async def close(self):
            pass

    class FakeResponseGroundedness:
        def __init__(self, llm):
            pass

    class FakeEvaluation:
        def to_pandas(self):
            return pd.DataFrame({"faithfulness": [0.8]})

    def fake_build_llm(model):
        calls["langchain_model"] = model
        return "judge-llm"

    def fake_evaluate(dataset, **kwargs):
        calls["ragas_model"] = kwargs["llm"]
        return FakeEvaluation()

    def fake_llm_factory(model, client):
        calls["groundedness_model"] = model
        return "groundedness-llm"

    async def fake_score_groundedness(records, scorer):
        return 0.7, len(records)

    monkeypatch.setattr(ragas_eval, "get_settings", Settings)
    monkeypatch.setattr(ragas_eval, "build_llm", fake_build_llm)
    monkeypatch.setattr(ragas_eval, "LangchainLLMWrapper", lambda llm: llm)
    monkeypatch.setattr(ragas_eval, "get_embeddings", lambda: object())
    monkeypatch.setattr(ragas_eval, "LangchainEmbeddingsWrapper", lambda embeddings: embeddings)
    monkeypatch.setattr(ragas_eval, "evaluate", fake_evaluate)
    monkeypatch.setattr(ragas_eval, "AsyncOpenAI", FakeClient)
    monkeypatch.setattr(ragas_eval, "llm_factory", fake_llm_factory)
    monkeypatch.setattr(ragas_eval, "ResponseGroundedness", FakeResponseGroundedness)
    monkeypatch.setattr(ragas_eval, "_score_response_groundedness", fake_score_groundedness)

    await ragas_eval.run_ragas(
        [{"question": "q", "answer": "a", "contexts": ["context"]}]
    )

    assert calls == {
        "langchain_model": "gemma3:1b",
        "ragas_model": "judge-llm",
        "groundedness_model": "gemma3:1b",
    }
