"""Graph nodes. Routing and grading use structured output, so the edges in graph.py branch
on typed fields instead of parsing free text."""

import asyncio

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agent.prompts import (
    ANSWER_RELEVANCE_PROMPT,
    GENERATION_SYSTEM_PROMPT,
    GRADE_DOCUMENT_PROMPT,
    HALLUCINATION_GRADE_PROMPT,
    REWRITE_SYSTEM_PROMPT,
    ROUTER_SYSTEM_PROMPT,
    AnswerRelevanceGrade,
    DocumentGrade,
    HallucinationGrade,
    RouteDecision,
)
from app.agent.state import AgentState
from app.llm import build_llm
from app.logging_utils import logger
from app.tools.client import fetch_provisions, search_documents
from app.tools.gdpr import extract_references


def load_turn(state: AgentState) -> dict:
    """Reset per-turn state so nothing leaks between turns of the same conversation."""
    last_human = next(m for m in reversed(state["messages"]) if isinstance(m, HumanMessage))
    return {
        "question": last_human.content,
        "rewritten_question": None,
        "route": "",
        "documents": [],
        "generation": "",
        "citations": [],
        "grounded": None,
        "answer_relevant": None,
        "retrieval_attempts": 0,
    }


def route_question(state: AgentState) -> dict:
    router = build_llm().with_structured_output(RouteDecision)
    decision = router.invoke(
        [SystemMessage(content=ROUTER_SYSTEM_PROMPT), HumanMessage(content=state["question"])]
    )
    return {"route": decision.datasource}


async def retrieve(state: AgentState) -> dict:
    query = state.get("rewritten_question") or state["question"]
    # An explicitly named "Article N" / "Recital N" is fetched exactly (via MCP), since
    # similarity search can miss it.
    references = extract_references(query)
    if references:
        exact, hybrid = await asyncio.gather(
            fetch_provisions(references),
            search_documents(query),
        )
    else:
        exact = []
        hybrid = await search_documents(query)

    if references:
        logger.info("   references=%s -> exact=%s", references, [d.metadata["citation"] for d in exact])
    exact_citations = {d.metadata["citation"] for d in exact}
    documents = exact + [d for d in hybrid if d.metadata.get("citation") not in exact_citations]
    return {"documents": documents}


def grade_documents(state: AgentState) -> dict:
    grader = build_llm().with_structured_output(DocumentGrade)
    question = state.get("rewritten_question") or state["question"]
    relevant_docs = []
    for doc in state["documents"]:
        if doc.metadata.get("exact_match"):
            relevant_docs.append(doc)
            continue
        prompt = GRADE_DOCUMENT_PROMPT.format(question=question, document=doc.page_content)
        relevant = grader.invoke(prompt).relevant
        logger.info("   %s relevant=%s", doc.metadata.get("citation", "?"), relevant)
        if relevant:
            relevant_docs.append(doc)
    return {"documents": relevant_docs}


def rewrite_query(state: AgentState) -> dict:
    llm = build_llm(temperature=0.3)
    question = state.get("rewritten_question") or state["question"]
    rewritten = llm.invoke(REWRITE_SYSTEM_PROMPT.format(question=question)).content
    return {
        "rewritten_question": rewritten.strip(),
        "retrieval_attempts": state.get("retrieval_attempts", 0) + 1,
    }


def generate(state: AgentState) -> dict:
    documents = state.get("documents", [])
    if documents:
        context = "\n\n".join(
            f"[{doc.metadata.get('citation', doc.metadata.get('doc_id', '?'))}] {doc.page_content}"
            for doc in documents
        )
    else:
        context = "No relevant GDPR text was found for this question."

    system = SystemMessage(content=GENERATION_SYSTEM_PROMPT.format(context=context))
    response = build_llm().invoke([system, *state["messages"]])

    citations = sorted({doc.metadata["citation"] for doc in documents if doc.metadata.get("citation")})
    return {"generation": response.content, "citations": citations}


def grade_hallucination(state: AgentState) -> dict:
    if not state.get("documents"):
        # A direct answer has no retrieved context to check against.
        return {"grounded": True}
    grader = build_llm().with_structured_output(HallucinationGrade)
    context = "\n\n".join(doc.page_content for doc in state["documents"])
    prompt = HALLUCINATION_GRADE_PROMPT.format(context=context, answer=state["generation"])
    return {"grounded": grader.invoke(prompt).grounded}


def grade_answer_relevance(state: AgentState) -> dict:
    grader = build_llm().with_structured_output(AnswerRelevanceGrade)
    prompt = ANSWER_RELEVANCE_PROMPT.format(question=state["question"], answer=state["generation"])
    return {"answer_relevant": grader.invoke(prompt).relevant}


def finalize(state: AgentState) -> dict:
    return {"messages": [AIMessage(content=state["generation"])]}
