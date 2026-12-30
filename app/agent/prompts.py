"""Structured-output schemas and prompt templates for every graph node.

Keeping grading/routing as structured Pydantic output (not "parse the LLM's prose") is
what makes the conditional edges in graph.py reliable instead of regex-fragile.
"""

from typing import Literal

from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    datasource: Literal["vectorstore", "direct"] = Field(
        description=(
            "'vectorstore' if answering well requires GDPR legal text (articles/recitals); "
            "'direct' for greetings, small talk, or meta questions about the assistant itself."
        )
    )


class DocumentGrade(BaseModel):
    relevant: bool = Field(description="True if this passage helps answer the question, even partially.")


class HallucinationGrade(BaseModel):
    grounded: bool = Field(
        description="True only if every factual/legal claim in the answer is supported by the given context."
    )
    reasoning: str = Field(description="One concise sentence explaining the verdict.")


class AnswerRelevanceGrade(BaseModel):
    relevant: bool = Field(description="True if the answer actually addresses the question that was asked.")
    reasoning: str = Field(description="One concise sentence explaining the verdict.")


ROUTER_SYSTEM_PROMPT = (
    "You route a user's question to the right handling path for a GDPR assistant. "
    "Pick 'vectorstore' whenever the question is about GDPR rules, rights, obligations, "
    "definitions, or anything that benefits from citing the regulation. "
    "Pick 'direct' only for greetings, thanks, or questions about the assistant itself (not GDPR)."
)

GRADE_DOCUMENT_PROMPT = (
    "Question: {question}\n\n"
    "Retrieved passage:\n{document}\n\n"
    "Does this passage contain information relevant to answering the question, even partially? "
    "Judge strictly: unrelated articles/recitals that merely share a keyword are NOT relevant."
)

GENERATION_SYSTEM_PROMPT = (
    "You are a GDPR assistant. Answer the user's question using ONLY the "
    "context below, which is verbatim text from Regulation (EU) 2016/679 (articles and recitals).\n\n"
    "Rules:\n"
    "- Cite every claim with the bracketed citation tag shown before the relevant passage, "
    "e.g. [GDPR Art. 6].\n"
    "- If the context does not fully answer the question, say so explicitly rather than guessing.\n"
    "- This is a portfolio/demo assistant, not legal advice; do not claim otherwise.\n"
    "- Be concise and precise; prefer quoting/paraphrasing the legal text over generic commentary.\n\n"
    "Context:\n"
    "{context}"
)

CONDENSE_PROMPT = (
    "Conversation so far:\n"
    "{history}\n\n"
    "Follow-up question: {question}\n\n"
    "Rewrite the follow-up as one standalone question that can be understood without the "
    "conversation, replacing pronouns and references (\"it\", \"that article\", \"the exceptions\") "
    "with what they refer to. If it is already standalone, return it unchanged. "
    "Return ONLY the question."
)

REWRITE_SYSTEM_PROMPT = (
    "The following question did not retrieve clearly relevant GDPR passages:\n\n"
    "Question: {question}\n\n"
    "Rewrite it as a single, more specific, retrieval-friendly question. Use GDPR terminology "
    "(e.g. \"controller\", \"processor\", \"data subject\", \"lawful basis\", \"consent\", \"erasure\") "
    "where appropriate. Return ONLY the rewritten question, nothing else."
)

HALLUCINATION_GRADE_PROMPT = (
    "Context (verbatim GDPR text):\n"
    "{context}\n\n"
    "Answer to check:\n"
    "{answer}\n\n"
    "Is every factual/legal claim in the answer directly supported by the context above?"
)

ANSWER_RELEVANCE_PROMPT = (
    "Question: {question}\n\n"
    "Answer:\n"
    "{answer}\n\n"
    "Does this answer actually address the question that was asked "
    "(regardless of whether it cites sources correctly)?"
)
