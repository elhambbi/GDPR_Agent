"""Graph state: `messages` is the saved conversation; the rest is per-turn, reset by `load_turn`."""

from typing import Annotated, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

    question: str
    rewritten_question: str | None  # standalone
    route: str  # "vectorstore" | "direct"
    documents: list[Document]
    generation: str
    citations: list[str]
    grounded: bool | None
    answer_relevant: bool | None
    retrieval_attempts: int
