"""MCP server exposing the GDPR corpus as read-only tools (streamable HTTP at /mcp).
Any MCP client can use it; the agent uses get_article / get_recital too."""

from typing import Annotated

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field

from app.config import MCP_SEARCH_MAX_LIMIT, get_settings
from app.logging_utils import logger, setup_logging
from app.tools import gdpr

mcp = FastMCP(
    "gdpr",
    instructions="Read-only GDPR text: use get_article / get_recital when the number is known, "
    "search_gdpr otherwise. Not legal advice.",
)

_READ_ONLY = {"readOnlyHint": True, "idempotentHint": True, "openWorldHint": False}


def _provision(kind: gdpr.ProvisionKind, number: int) -> dict:
    result = gdpr.get_provision(kind, number)
    if result is None:
        raise ToolError(f"GDPR {kind} {number} does not exist.")
    logger.info("get_%s(%d)", kind, number)
    return result


@mcp.tool(annotations=_READ_ONLY)
def get_article(number: Annotated[int, Field(ge=1, le=99, description="Article number, 1-99")]) -> dict:
    """Full text of one GDPR article, with its title and citation."""
    return _provision("article", number)


@mcp.tool(annotations=_READ_ONLY)
def get_recital(number: Annotated[int, Field(ge=1, le=173, description="Recital number, 1-173")]) -> dict:
    """Full text of one GDPR recital, with its citation."""
    return _provision("recital", number)


@mcp.tool(annotations=_READ_ONLY)
def search_gdpr(
    query: Annotated[str, Field(min_length=3, max_length=500, description="Question or keywords")],
    limit: Annotated[
        int,
        Field(ge=1, le=MCP_SEARCH_MAX_LIMIT, description="Maximum number of passages"),
    ] = get_settings().mcp_search_default_limit,
) -> list[dict]:
    """Hybrid search (semantic + keyword, reranked) over GDPR articles and recitals."""
    logger.info("search_gdpr(%r, limit=%d)", query, limit)
    return gdpr.search_provisions(query, k=limit)


if __name__ == "__main__":
    setup_logging()
    settings = get_settings()
    mcp.run(transport="http", host=settings.mcp_host, port=settings.mcp_port, path="/mcp")
