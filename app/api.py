"""FastAPI service: the chat API (`/chat`), a minimal chat page (`/`) and interactive API docs (`/docs`)."""

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, RedirectResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from app.agent.checkpointer import open_checkpointer
from app.agent.graph import build_graph
from app.config import get_settings
from app.logging_utils import logger, setup_logging
from app.observability import trace_config

setup_logging()


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    async with open_checkpointer() as checkpointer:
        application.state.checkpointer = checkpointer
        application.state.checkpointer_ready = False
        application.state.checkpointer_setup_lock = asyncio.Lock()
        application.state.graph = build_graph(checkpointer=checkpointer)
        yield


app = FastAPI(
    title="GDPR RAG Agent",
    description="Agentic RAG over the GDPR. Not legal advice.",
    lifespan=lifespan,
)


class ChatRequest(BaseModel):
    thread_id: str
    message: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[str]
    route: str
    grounded: bool | None
    retrieval_attempts: int


async def _ensure_checkpointer_setup(application: FastAPI) -> None:
    if application.state.checkpointer_ready:
        return
    async with application.state.checkpointer_setup_lock:
        if not application.state.checkpointer_ready:
            await application.state.checkpointer.setup()
            application.state.checkpointer_ready = True


@app.get("/", include_in_schema=False)
def chat_page():
    # no-cache: the browser revalidates, so UI changes show up without a hard refresh
    page = Path(__file__).parent / "static" / "index.html"
    return FileResponse(page, headers={"Cache-Control": "no-cache"})


@app.get("/chat", include_in_schema=False)
def chat_page_redirect():
    return RedirectResponse("/", status_code=307)


@app.get("/health")
def health():
    return {"status": "ok", "llm_model": get_settings().ollama_model}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, http_request: Request) -> ChatResponse:
    logger.info("=== chat thread=%s question=%r", request.thread_id, request.message)
    start = time.perf_counter()
    await _ensure_checkpointer_setup(http_request.app)
    result = await http_request.app.state.graph.ainvoke(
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
