"""Conversation history: keep it within the model's context window, and make follow-up
questions standalone so retrieval can find the right passages."""

from functools import lru_cache

from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.messages import get_buffer_string

from app.agent.prompts import CONDENSE_PROMPT
from app.agent.state import AgentState
from app.config import get_settings
from app.llm import build_llm

MAX_HISTORY_CHARS = 2000  # of recent history shown to the question rewriter


@lru_cache
def get_summarizer() -> SummarizationMiddleware:
    settings = get_settings()
    return SummarizationMiddleware(
        model=build_llm(),
        trigger=("tokens", settings.history_summarize_at_tokens),
        keep=("tokens", settings.history_keep_tokens),
    )


def summarize_history(state: AgentState) -> dict:
    """Once the saved messages pass the token threshold, replace the older ones with a model-written
    summary and keep the recent ones. Uses LangChain's SummarizationMiddleware; its `before_model`
    hook doesn't need the agent runtime, so it can run as a plain graph node."""
    return get_summarizer().before_model(state, runtime=None) or {}


def condense_question(state: AgentState) -> dict:
    """Rewrite a follow-up ("and its exceptions?") into a standalone question. The first message
    of a conversation has nothing to resolve, so it costs no model call."""
    previous = state["messages"][:-1]
    if not previous:
        return {}
    history = get_buffer_string(previous[-4:])[-MAX_HISTORY_CHARS:]
    prompt = CONDENSE_PROMPT.format(history=history, question=state["question"])
    standalone = build_llm().invoke(prompt).content.strip()
    return {"question": standalone or state["question"]}
