"""The agent's MCP client for exact provision lookups and hybrid GDPR search."""

import asyncio

from fastmcp import Client
from fastmcp.exceptions import ToolError
from fastmcp.telemetry import suppress_fastmcp_telemetry
from langchain_core.documents import Document
from langfuse import get_client

from app.config import MCP_SEARCH_MAX_LIMIT, get_settings
from app.logging_utils import logger

MAX_REFERENCES = 3  # provisions are long and the local model's context is small


async def _call_tool(client: Client, name: str, arguments: dict):
    if not get_settings().tracing_enabled:
        return await client.call_tool(name, arguments)

    with get_client().start_as_current_observation(
        as_type="tool", name=name, input=arguments
    ) as observation:
        # Avoid duplicate telemetry; this call is already traced by Langfuse.
        with suppress_fastmcp_telemetry():
            result = await client.call_tool(name, arguments)
        observation.update(output=result.structured_content)
        return result


async def _fetch_via_mcp(transport, references: list[tuple[str, int]]) -> list[dict]:
    provisions = []
    async with Client(transport, timeout=get_settings().mcp_timeout_seconds) as client:
        for kind, number in references:
            try:
                result = await _call_tool(client, f"get_{kind}", {"number": number})
            except ToolError as exc:  # e.g. "Article 500" - not a provision, not an outage
                logger.info("   mcp get_%s(%d): %s", kind, number, exc)
                continue
            provisions.append(result.structured_content)
    return provisions


async def _search_via_mcp(transport, query: str, limit: int) -> list[dict]:
    async with Client(transport, timeout=get_settings().mcp_timeout_seconds) as client:
        result = await _call_tool(client, "search_gdpr", {"query": query, "limit": limit})
    structured_content = result.structured_content
    if not isinstance(structured_content, dict) or not isinstance(structured_content.get("result"), list):
        raise TypeError("MCP search_gdpr returned an unexpected result")
    return structured_content["result"]


def _to_document(provision: dict, *, exact_match: bool = False) -> Document:
    max_chars = get_settings().lookup_max_chars
    text = provision["text"]
    if exact_match and len(text) > max_chars:
        text = text[:max_chars].rstrip() + " [...truncated]"
    metadata = {k: v for k, v in provision.items() if k != "text"}
    if exact_match:
        # Exact references can skip the LLM relevance check.
        metadata["exact_match"] = True
    return Document(page_content=text, metadata=metadata)


def fetch_provisions(references: list[tuple[str, int]], transport=None) -> list[Document]:
    """`transport` overrides MCP_SERVER_URL (e.g. a FastMCP instance, in tests)."""
    transport = transport or get_settings().mcp_server_url
    provisions = asyncio.run(_fetch_via_mcp(transport, references[:MAX_REFERENCES]))
    return [_to_document(p, exact_match=True) for p in provisions]


def search_documents(query: str, transport=None) -> list[Document]:
    """Search via MCP, returning the same documents used by the agent's retrieval node."""
    settings = get_settings()
    transport = transport or settings.mcp_server_url
    limit = min(settings.rerank_top_n, MCP_SEARCH_MAX_LIMIT)
    provisions = asyncio.run(_search_via_mcp(transport, query, limit))
    return [_to_document(provision) for provision in provisions]
