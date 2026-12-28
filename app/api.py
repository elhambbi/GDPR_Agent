"""FastAPI service: the chat API (`/chat`), a minimal chat page (`/`) and interactive API docs (`/docs`)."""

import time
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from app.agent.checkpointer import get_checkpointer
from app.agent.graph import build_graph
from app.config import get_settings
from app.logging_utils import logger, setup_logging
from app.observability import trace_config

setup_logging()

app = FastAPI(title="GDPR RAG Agent", description="Agentic RAG over the GDPR. Not legal advice.")


class ChatRequest(BaseModel):
    thread_id: str
    message: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[str]
    route: str
    grounded: bool | None
    retrieval_attempts: int


@lru_cache
def get_graph():
    return build_graph(checkpointer=get_checkpointer())


@app.get("/", include_in_schema=False)
def chat_page():
    # no-cache: the browser revalidates, so UI changes show up without a hard refresh
    page = Path(__file__).parent / "static" / "index.html"
    return FileResponse(page, headers={"Cache-Control": "no-cache"})


@app.get("/health")
def health():
    return {"status": "ok", "llm_model": get_settings().ollama_model}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    logger.info("=== chat thread=%s question=%r", request.thread_id, request.message)
    start = time.perf_counter()
    result = get_graph().invoke(
        {"messages": [HumanMessage(content=request.message)]}, config=trace_config(request.thread_id)
    )
    response = ChatResponse(
        answer=result["generation"],
        citations=result["citations"],
        route=result["route"],
        grounded=result["grounded"],
        retrieval_attempts=result["retrieval_attempts"],
    )
    logger.info("=== done in %.1fs %s", time.perf_counter() - start, response.model_dump(exclude={"answer"}))
    return response
