"""Postgres-backed conversation memory, one conversation per `thread_id`."""

from functools import lru_cache

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import get_settings

_CONNECTION_KWARGS = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}


@lru_cache
def get_checkpointer() -> PostgresSaver:
    settings = get_settings()
    # Cap concurrent PostgreSQL connections; additional work waits for one to be available.
    pool = ConnectionPool(
        conninfo=settings.postgres_dsn, max_size=5, kwargs=_CONNECTION_KWARGS, open=True
    )
    checkpointer = PostgresSaver(pool)
    # PostgresSaver creates its tables and applies pending migrations (schema link in README Resources).
    checkpointer.setup()
    return checkpointer
