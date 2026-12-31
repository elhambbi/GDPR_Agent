"""Factory for the chat LLM."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama

from app.config import get_settings


def build_llm(temperature: float = 0.0, model: str | None = None) -> BaseChatModel:
    settings = get_settings()
    model_name = model if model is not None else settings.ollama_model
    return ChatOllama(
        model=model_name,
        base_url=settings.ollama_base_url,
        temperature=temperature,
        num_ctx=settings.num_ctx,
        # Qwen3 emits a long hidden <think> trace by default; on CPU that dominates latency.
        reasoning=False if model_name.startswith("qwen3") else None,
    )
