from app.config import Settings, get_settings


def test_settings_reads_environment_variables(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:4b")
    monkeypatch.setenv("OLLAMA_JUDGE_MODEL", "gemma3:4b")
    monkeypatch.setenv("NUM_CTX", "8192")
    monkeypatch.setenv("RETRIEVAL_TOP_K", "12")
    monkeypatch.setenv("CHUNK_SIZE", "1000")
    monkeypatch.setenv("CHUNK_OVERLAP", "150")
    monkeypatch.setenv("MCP_SEARCH_DEFAULT_LIMIT", "3")

    get_settings.cache_clear()
    try:
        settings = get_settings()
    finally:
        get_settings.cache_clear()

    assert settings.ollama_model == "qwen3:4b"
    assert settings.ollama_judge_model == "gemma3:4b"
    assert settings.num_ctx == 8192
    assert settings.retrieval_top_k == 12
    assert settings.chunk_size == 1000
    assert settings.chunk_overlap == 150
    assert settings.mcp_search_default_limit == 3


def test_mcp_timeout_allows_cold_model_startup(monkeypatch):
    monkeypatch.delenv("MCP_TIMEOUT_SECONDS", raising=False)
    assert Settings(_env_file=None).mcp_timeout_seconds == 120.0


def test_judge_model_defaults_to_gemma3_1b(monkeypatch):
    monkeypatch.delenv("OLLAMA_JUDGE_MODEL", raising=False)
    assert Settings(_env_file=None).ollama_judge_model == "gemma3:1b"


def test_llm_builder_can_select_judge_without_changing_agent_model(monkeypatch):
    from app import llm

    monkeypatch.setattr(llm, "get_settings", lambda: Settings(_env_file=None))

    assert llm.build_llm().model == "qwen3:1.7b"
    assert llm.build_llm(model="gemma3:1b").model == "gemma3:1b"
