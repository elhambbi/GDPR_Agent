"""The agent graph (diagram in the README). One `retrieval_attempts` counter bounds every
rewrite loop, so the graph can self-correct but never cycle forever."""

from langgraph.graph import END, StateGraph

from app.agent.edges import after_answer_relevance, after_grading, after_hallucination_check, after_routing
from app.agent.history import condense_question, summarize_history
from app.agent.nodes import (
    finalize,
    generate,
    grade_answer_relevance,
    grade_documents,
    grade_hallucination,
    load_turn,
    retrieve,
    rewrite_query,
    route_question,
)
from app.agent.state import AgentState
from app.logging_utils import logged_node


def build_graph(checkpointer=None):
    graph = StateGraph(AgentState)

    for node in (
        summarize_history,
        load_turn,
        condense_question,
        route_question,
        retrieve,
        grade_documents,
        rewrite_query,
        generate,
        grade_hallucination,
        grade_answer_relevance,
        finalize,
    ):
        graph.add_node(node.__name__, logged_node(node.__name__, node))

    graph.set_entry_point("summarize_history")
    graph.add_edge("summarize_history", "load_turn")
    graph.add_edge("load_turn", "condense_question")
    graph.add_edge("condense_question", "route_question")
    graph.add_conditional_edges(
        "route_question", after_routing, {"retrieve": "retrieve", "generate": "generate"}
    )
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents", after_grading, {"generate": "generate", "rewrite_query": "rewrite_query"}
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate", "grade_hallucination")
    graph.add_conditional_edges(
        "grade_hallucination",
        after_hallucination_check,
        {"grade_answer_relevance": "grade_answer_relevance", "rewrite_query": "rewrite_query"},
    )
    graph.add_conditional_edges(
        "grade_answer_relevance",
        after_answer_relevance,
        {"finalize": "finalize", "rewrite_query": "rewrite_query"},
    )
    graph.add_edge("finalize", END)

    return graph.compile(checkpointer=checkpointer)
