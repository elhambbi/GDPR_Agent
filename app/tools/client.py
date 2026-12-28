"""The agent's MCP client: fetches explicitly named provisions ("Article 17") from the MCP server."""

import asyncio

from fastmcp import Client
from fastmcp.exceptions import ToolError
from langchain_core.documents import Document

from app.config import get_settings
from app.logging_utils import logger

MAX_REFERENCES = 3  # provisions are long and the local model's context is small


async def _fetch_via_mcp(transport, references: list[tuple[str, int]]) -> list[dict]:
    provisions = []
    async with Client(transport, timeout=get_settings().mcp_timeout_seconds) as client:
        for kind, number in references:
            try:
                result = await client.call_tool(f"get_{kind}", {"number": number})
            except ToolError as exc:  # e.g. "Article 500" - not a provision, not an outage
                logger.info("   mcp get_%s(%d): %s", kind, number, exc)
                continue
            provisions.append(result.structured_content)
    return provisions


def _to_document(provision: dict) -> Document:
    max_chars = get_settings().lookup_max_chars
    text = provision["text"]
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + " [...truncated]"
    metadata = {k: v for k, v in provision.items() if k != "text"}
    # Lets grade_documents skip the LLM relevance check: the user named this provision.
    metadata["exact_match"] = True
    return Document(page_content=text, metadata=metadata)


def fetch_provisions(references: list[tuple[str, int]], transport=None) -> list[Document]:
    """`transport` overrides MCP_SERVER_URL (e.g. a FastMCP instance, in tests)."""
    transport = transport or get_settings().mcp_server_url
    provisions = asyncio.run(_fetch_via_mcp(transport, references[:MAX_REFERENCES]))
    return [_to_document(p) for p in provisions]
