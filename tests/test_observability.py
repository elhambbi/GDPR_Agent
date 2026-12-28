from app import observability


def test_trace_config_uses_thread_id_for_langfuse_session(monkeypatch):
    handler = object()
    monkeypatch.setattr(observability, "_langfuse_handler", lambda: handler)

    config = observability.trace_config("chat-thread-1")

    assert config == {
        "configurable": {"thread_id": "chat-thread-1"},
        "metadata": {"langfuse_session_id": "chat-thread-1"},
        "callbacks": [handler],
    }
