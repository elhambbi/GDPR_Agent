"""Optional Langfuse tracing: on when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set."""

import os
from functools import lru_cache

from app.config import get_settings


@lru_cache
def _langfuse_handler():
    settings = get_settings()
    if not settings.tracing_enabled:
        return None
    # The Langfuse client reads its credentials from the environment.
    os.environ["LANGFUSE_PUBLIC_KEY"] = settings.langfuse_public_key
    os.environ["LANGFUSE_SECRET_KEY"] = settings.langfuse_secret_key
    os.environ["LANGFUSE_HOST"] = settings.langfuse_host
    from langfuse.langchain import CallbackHandler

    return CallbackHandler()


def trace_config(thread_id: str) -> dict:
    """The `config` for graph.invoke: the checkpointer thread id, plus tracing if enabled."""
    config: dict = {"configurable": {"thread_id": thread_id}}
    handler = _langfuse_handler()
    if handler is not None:
        config["callbacks"] = [handler]
    return config
