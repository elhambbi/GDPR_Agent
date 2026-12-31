"""GDPR lookup tools, the MCP server that exposes them, and the agent-side client.
The MCP server is exercised in-memory (no network); the corpus files are the real ones."""

from types import SimpleNamespace

import pytest
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError

from app.agent import nodes
from app.mcp_server import mcp
from app.tools import client as tool_client
from app.tools.gdpr import extract_references, get_provision


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("What does Article 17 say?", [("article", 17)]),
        ("Compare Art. 6 and recital 47, and art 6 again", [("article", 6), ("recital", 47)]),
        ("What is personal data?", []),
    ],
)
def test_extract_references(text, expected):
    assert extract_references(text) == expected


def test_get_provision_reads_article_and_handles_missing():
    article = get_provision("article", 17)
    assert article["citation"] == "GDPR Art. 17"
    assert "erasure" in article["text"]
    assert get_provision("article", 500) is None


@pytest.mark.asyncio
async def test_mcp_server_exposes_read_only_tools_and_validates_input():
    async with Client(mcp) as client:
        tools = {t.name: t for t in await client.list_tools()}
        assert set(tools) == {"get_article", "get_recital", "search_gdpr"}
        assert all(t.annotations.read_only_hint for t in tools.values())

        result = await client.call_tool("get_recital", {"number": 47})
        assert result.structured_content["citation"] == "GDPR Recital 47"

        with pytest.raises(ToolError):
            await client.call_tool("get_article", {"number": 500})


@pytest.mark.asyncio
async def test_fetch_provisions_through_mcp_marks_exact_matches_and_truncates(monkeypatch):
    monkeypatch.setattr(tool_client.get_settings(), "lookup_max_chars", 200)
    docs = await tool_client.fetch_provisions([("article", 17), ("article", 500)], transport=mcp)
    assert [d.metadata["citation"] for d in docs] == ["GDPR Art. 17"]
    assert docs[0].metadata["exact_match"] is True
    assert docs[0].page_content.endswith("[...truncated]")


@pytest.mark.asyncio
async def test_fetch_provisions_traces_mcp_tool_call(monkeypatch):
    class Observation:
        def __init__(self):
            self.output = None

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def update(self, *, output):
            self.output = output

    class Langfuse:
        def __init__(self):
            self.observations = []

        def start_as_current_observation(self, **kwargs):
            observation = Observation()
            self.observations.append((kwargs, observation))
            return observation

    langfuse = Langfuse()
    settings = SimpleNamespace(mcp_timeout_seconds=10, lookup_max_chars=3000, tracing_enabled=True)
    monkeypatch.setattr(tool_client, "get_settings", lambda: settings)
    monkeypatch.setattr(tool_client, "get_client", lambda: langfuse)

    docs = await tool_client.fetch_provisions([("recital", 47)], transport=mcp)

    assert len(langfuse.observations) == 1
    parameters, observation = langfuse.observations[0]
    assert parameters == {
        "as_type": "tool",
        "name": "get_recital",
        "input": {"number": 47},
    }
    assert observation.output["citation"] == "GDPR Recital 47"
    assert docs[0].metadata["citation"] == "GDPR Recital 47"


@pytest.mark.asyncio
async def test_search_documents_calls_mcp_and_traces_search(monkeypatch):
    from contextlib import contextmanager

    calls = []
    suppressions = []
    search_server = FastMCP("search-test")

    @search_server.tool
    def search_gdpr(query: str, limit: int) -> list[dict]:
        calls.append((query, limit))
        return [{"citation": "GDPR Art. 6", "doc_id": "art-6#0", "text": "lawfulness passage"}]

    class Observation:
        def __init__(self):
            self.output = None

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def update(self, *, output):
            self.output = output

    class Langfuse:
        def __init__(self):
            self.observations = []

        def start_as_current_observation(self, **kwargs):
            observation = Observation()
            self.observations.append((kwargs, observation))
            return observation

    @contextmanager
    def suppress_telemetry():
        suppressions.append(True)
        yield

    langfuse = Langfuse()
    settings = SimpleNamespace(
        mcp_timeout_seconds=10,
        lookup_max_chars=3000,
        tracing_enabled=True,
        mcp_server_url="http://localhost:8001/mcp",
        rerank_top_n=4,
    )
    monkeypatch.setattr(tool_client, "get_settings", lambda: settings)
    monkeypatch.setattr(tool_client, "get_client", lambda: langfuse)
    monkeypatch.setattr(tool_client, "suppress_fastmcp_telemetry", suppress_telemetry)

    docs = await tool_client.search_documents("lawfulness", transport=search_server)

    assert calls == [("lawfulness", 4)]
    assert suppressions == [True]
    assert docs[0].page_content == "lawfulness passage"
    assert docs[0].metadata["citation"] == "GDPR Art. 6"
    assert "exact_match" not in docs[0].metadata
    parameters, observation = langfuse.observations[0]
    assert parameters == {
        "as_type": "tool",
        "name": "search_gdpr",
        "input": {"query": "lawfulness", "limit": 4},
    }
    assert observation.output["result"][0]["citation"] == "GDPR Art. 6"


def test_grade_documents_keeps_exact_matches_without_llm(monkeypatch, make_stub_llm, sample_documents):
    doc = sample_documents[0]
    exact = doc.model_copy(update={"metadata": {**doc.metadata, "exact_match": True}})
    # An empty stub raises IndexError on any LLM call.
    monkeypatch.setattr(nodes, "build_llm", lambda *a, **k: make_stub_llm([]))
    result = nodes.grade_documents({"question": "Article 6?", "documents": [exact]})
    assert result["documents"] == [exact]
