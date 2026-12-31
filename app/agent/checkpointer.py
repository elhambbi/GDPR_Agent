"""Postgres-backed conversation memory, one conversation per `thread_id`."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.config import get_settings

_CONNECTION_KWARGS = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}


@asynccontextmanager
async def open_checkpointer() -> AsyncIterator[AsyncPostgresSaver]:
    """Keep the async connection pool alive for the app's lifespan."""
    settings = get_settings()
    # Cap concurrent PostgreSQL connections; additional work waits for one to be available.
    async with AsyncConnectionPool(
        conninfo=settings.postgres_dsn,
        max_size=5,
        kwargs=_CONNECTION_KWARGS,
        open=False,
    ) as pool:
        yield AsyncPostgresSaver(pool)
