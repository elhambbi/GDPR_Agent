"""Routing decisions for the graph's conditional edges."""

from app.agent.state import AgentState
from app.config import get_settings


def after_routing(state: AgentState) -> str:
    return "retrieve" if state["route"] == "vectorstore" else "generate"


def attempts_exhausted(state: AgentState) -> bool:
    return state.get("retrieval_attempts", 0) >= get_settings().max_retrieval_retries


def after_grading(state: AgentState) -> str:
    if state["documents"] or attempts_exhausted(state):
        return "generate"
    return "rewrite_query"


def after_hallucination_check(state: AgentState) -> str:
    if state["grounded"] or attempts_exhausted(state):
        return "grade_answer_relevance"
    return "rewrite_query"


def after_answer_relevance(state: AgentState) -> str:
    if state["answer_relevant"] or attempts_exhausted(state):
        return "finalize"
    return "rewrite_query"
