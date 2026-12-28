"""GDPR lookup tools, the MCP server that exposes them, and the agent-side client.
The MCP server is exercised in-memory (no network); the corpus files are the real ones."""

import pytest
from fastmcp import Client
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


def test_fetch_provisions_through_mcp_marks_exact_matches_and_truncates(monkeypatch):
    monkeypatch.setattr(tool_client.get_settings(), "lookup_max_chars", 200)
    docs = tool_client.fetch_provisions([("article", 17), ("article", 500)], transport=mcp)
    assert [d.metadata["citation"] for d in docs] == ["GDPR Art. 17"]
    assert docs[0].metadata["exact_match"] is True
    assert docs[0].page_content.endswith("[...truncated]")


def test_grade_documents_keeps_exact_matches_without_llm(monkeypatch, make_stub_llm, sample_documents):
    doc = sample_documents[0]
    exact = doc.model_copy(update={"metadata": {**doc.metadata, "exact_match": True}})
    # An empty stub raises IndexError on any LLM call.
    monkeypatch.setattr(nodes, "build_llm", lambda *a, **k: make_stub_llm([]))
    result = nodes.grade_documents({"question": "Article 6?", "documents": [exact]})
    assert result["documents"] == [exact]
