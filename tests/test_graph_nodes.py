"""Node and edge tests with a stubbed LLM; they pin down the bounded self-correction loops."""

import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agent import nodes
from app.agent.edges import (
    after_answer_relevance,
    after_grading,
    after_hallucination_check,
    after_routing,
    attempts_exhausted,
)
from app.agent.prompts import AnswerRelevanceGrade, DocumentGrade, HallucinationGrade, RouteDecision
from app.logging_utils import logged_node


def test_load_turn_resets_scratch_state_and_picks_last_human_message():
    state = {
        "messages": [
            HumanMessage(content="first"),
            AIMessage(content="reply"),
            HumanMessage(content="second"),
        ],
        "retrieval_attempts": 3,  # stale, from a previous turn - must be reset
        "documents": ["stale"],
    }
    result = nodes.load_turn(state)

    assert result["question"] == "second"
    assert result["retrieval_attempts"] == 0
    assert result["documents"] == []
    assert result["rewritten_question"] is None


def test_route_question_returns_classifier_decision(monkeypatch, make_stub_llm):
    monkeypatch.setattr(
        nodes, "build_llm", lambda *a, **k: make_stub_llm([RouteDecision(datasource="direct")])
    )
    result = nodes.route_question({"question": "hi there"})
    assert result["route"] == "direct"


def test_grade_documents_filters_out_irrelevant(monkeypatch, make_stub_llm, sample_documents):
    monkeypatch.setattr(
        nodes,
        "build_llm",
        lambda *a, **k: make_stub_llm([DocumentGrade(relevant=True), DocumentGrade(relevant=False)]),
    )
    result = nodes.grade_documents(
        {"question": "what is lawfulness of processing?", "documents": sample_documents}
    )
    assert len(result["documents"]) == 1
    assert result["documents"][0].metadata["doc_id"] == sample_documents[0].metadata["doc_id"]


def test_rewrite_query_increments_attempts(monkeypatch, make_stub_llm):
    monkeypatch.setattr(nodes, "build_llm", lambda *a, **k: make_stub_llm(["rewritten question?"]))
    result = nodes.rewrite_query({"question": "orig", "retrieval_attempts": 1})
    assert result["rewritten_question"] == "rewritten question?"
    assert result["retrieval_attempts"] == 2


@pytest.mark.asyncio
async def test_retrieve_runs_exact_and_search_concurrently(monkeypatch, sample_documents):
    calls = []
    both_started = asyncio.Event()

    async def wait_for_both(name):
        calls.append(name)
        if len(calls) == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=1)

    async def fetch(references):
        assert references == [("article", 17)]
        await wait_for_both("exact")
        return [sample_documents[0]]

    async def search(query):
        assert query == "What are the exceptions to GDPR Article 17?"
        await wait_for_both("search")
        return sample_documents

    monkeypatch.setattr(nodes, "fetch_provisions", fetch)
    monkeypatch.setattr(nodes, "search_documents", search)

    result = await nodes.retrieve(
        {
            "question": "And what are its exceptions?",
            "rewritten_question": "What are the exceptions to GDPR Article 17?",
        }
    )

    assert set(calls) == {"exact", "search"}
    assert result["documents"] == sample_documents


@pytest.mark.asyncio
async def test_retrieve_calls_mcp_search_with_effective_query(monkeypatch, sample_documents):
    queries = []

    async def search(query):
        queries.append(query)
        return sample_documents

    async def fail_exact_lookup(_references):
        raise AssertionError("exact lookup should not run for questions without a named provision")

    monkeypatch.setattr(nodes, "search_documents", search)
    monkeypatch.setattr(nodes, "fetch_provisions", fail_exact_lookup)

    result = await nodes.retrieve(
        {
            "question": "And its exceptions?",
            "rewritten_question": "What lawful bases can organizations use?",
        }
    )

    assert queries == ["What lawful bases can organizations use?"]
    assert result["documents"] == sample_documents


@pytest.mark.asyncio
async def test_logged_node_awaits_async_node():
    async def node(state):
        return {"answer": state["question"]}

    wrapped = logged_node("retrieve", node)

    assert await wrapped({"question": "What does Article 6 say?"}) == {
        "answer": "What does Article 6 say?"
    }


def test_generate_builds_citations_from_documents(monkeypatch, make_stub_llm, sample_documents):
    monkeypatch.setattr(nodes, "build_llm", lambda *a, **k: make_stub_llm(["Here is the answer."]))
    state = {"documents": sample_documents, "messages": [HumanMessage(content="question?")]}
    result = nodes.generate(state)
    assert result["generation"] == "Here is the answer."
    assert result["citations"] == ["GDPR Art. 6", "GDPR Recital 47"]


def test_grade_hallucination_skips_llm_when_no_documents(monkeypatch):
    def _fail(*_a, **_k):
        raise AssertionError("build_llm should not be called when there are no documents to ground against")

    monkeypatch.setattr(nodes, "build_llm", _fail)
    result = nodes.grade_hallucination({"documents": [], "generation": "a direct reply"})
    assert result == {"grounded": True}


def test_grade_hallucination_uses_llm_when_documents_present(monkeypatch, make_stub_llm, sample_documents):
    monkeypatch.setattr(
        nodes,
        "build_llm",
        lambda *a, **k: make_stub_llm([HallucinationGrade(grounded=False, reasoning="nope")]),
    )
    result = nodes.grade_hallucination({"documents": sample_documents, "generation": "an answer"})
    assert result == {"grounded": False}


def test_grade_answer_relevance(monkeypatch, make_stub_llm):
    monkeypatch.setattr(
        nodes,
        "build_llm",
        lambda *a, **k: make_stub_llm([AnswerRelevanceGrade(relevant=True, reasoning="on topic")]),
    )
    result = nodes.grade_answer_relevance({"question": "q", "generation": "a"})
    assert result == {"answer_relevant": True}


def test_finalize_appends_ai_message():
    result = nodes.finalize({"generation": "the final answer"})
    assert result["messages"] == [AIMessage(content="the final answer")]


# --- conditional edges: the bounded self-correction logic ---------------------------


def test_after_routing_sends_vectorstore_to_retrieve():
    assert after_routing({"route": "vectorstore"}) == "retrieve"
    assert after_routing({"route": "direct"}) == "generate"


def test_after_grading_generates_when_documents_present():
    assert after_grading({"documents": ["doc"], "retrieval_attempts": 0}) == "generate"


def test_after_grading_rewrites_when_empty_and_attempts_remain():
    assert after_grading({"documents": [], "retrieval_attempts": 0}) == "rewrite_query"


def test_after_grading_gives_up_once_attempts_exhausted():
    assert after_grading({"documents": [], "retrieval_attempts": 2}) == "generate"


def test_after_hallucination_check_accepts_grounded_answers():
    assert after_hallucination_check({"grounded": True, "retrieval_attempts": 0}) == "grade_answer_relevance"


def test_after_hallucination_check_retries_when_ungrounded_and_attempts_remain():
    assert after_hallucination_check({"grounded": False, "retrieval_attempts": 0}) == "rewrite_query"


def test_after_hallucination_check_stops_retrying_once_exhausted():
    assert (
        after_hallucination_check({"grounded": False, "retrieval_attempts": 2}) == "grade_answer_relevance"
    )


def test_after_answer_relevance_finalizes_when_relevant():
    assert after_answer_relevance({"answer_relevant": True, "retrieval_attempts": 0}) == "finalize"


def test_after_answer_relevance_retries_when_irrelevant_and_attempts_remain():
    assert after_answer_relevance({"answer_relevant": False, "retrieval_attempts": 0}) == "rewrite_query"


def test_attempts_exhausted_uses_configured_max(monkeypatch):
    from app import config
    from app.agent import edges

    settings = config.Settings(max_retrieval_retries=1)
    monkeypatch.setattr(edges, "get_settings", lambda: settings)
    assert attempts_exhausted({"retrieval_attempts": 1}) is True
    assert attempts_exhausted({"retrieval_attempts": 0}) is False
