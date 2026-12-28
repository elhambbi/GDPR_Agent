"""History handling: summarization past a token threshold, and standalone follow-up questions."""

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage

from app import config
from app.agent import history


def _conversation(turns: int) -> list:
    messages = []
    for i in range(turns):
        messages.append(HumanMessage(content=f"question {i} " + "word " * 60))
        messages.append(AIMessage(content="answer " + "word " * 60))
    return messages + [HumanMessage(content="latest question")]


def _use_summarizer(monkeypatch, trigger_tokens: int):
    settings = config.Settings(history_summarize_at_tokens=trigger_tokens, history_keep_tokens=100)
    monkeypatch.setattr(history, "get_settings", lambda: settings)
    monkeypatch.setattr(history, "build_llm", lambda *a, **k: FakeListChatModel(responses=["THE SUMMARY"]))
    history.get_summarizer.cache_clear()


def test_summarize_history_leaves_short_conversations_alone(monkeypatch):
    _use_summarizer(monkeypatch, trigger_tokens=10_000)
    assert history.summarize_history({"messages": _conversation(2)}) == {}


def test_summarize_history_replaces_old_messages_but_keeps_the_latest(monkeypatch):
    _use_summarizer(monkeypatch, trigger_tokens=200)
    messages = _conversation(6)
    update = history.summarize_history({"messages": messages})["messages"]

    assert isinstance(update[0], RemoveMessage)  # the old history is cleared...
    new_history = update[1:]
    assert "THE SUMMARY" in new_history[0].content  # ...replaced by the summary...
    assert new_history[-1].content == "latest question"  # ...plus the most recent messages
    assert len(new_history) < len(messages)


def test_condense_question_skips_the_model_on_the_first_message(monkeypatch, make_stub_llm):
    monkeypatch.setattr(history, "build_llm", lambda *a, **k: make_stub_llm([]))  # a call would IndexError
    state = {"messages": [HumanMessage(content="What is consent?")], "question": "What is consent?"}
    assert history.condense_question(state) == {}


def test_condense_question_rewrites_follow_ups(monkeypatch, make_stub_llm):
    standalone = "What are the exceptions to the right to erasure?"
    monkeypatch.setattr(history, "build_llm", lambda *a, **k: make_stub_llm([standalone]))
    state = {
        "messages": [
            HumanMessage(content="What is the right to erasure?"),
            AIMessage(content="Article 17 lets a data subject request erasure."),
            HumanMessage(content="and the exceptions?"),
        ],
        "question": "and the exceptions?",
    }
    assert history.condense_question(state) == {"question": standalone}
