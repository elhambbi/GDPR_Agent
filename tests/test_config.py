from app.config import get_settings


def test_settings_reads_environment_variables(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:4b")
    monkeypatch.setenv("NUM_CTX", "8192")
    monkeypatch.setenv("RETRIEVAL_TOP_K", "12")

    get_settings.cache_clear()
    try:
        settings = get_settings()
    finally:
        get_settings.cache_clear()

    assert settings.ollama_model == "qwen3:4b"
    assert settings.num_ctx == 8192
    assert settings.retrieval_top_k == 12
