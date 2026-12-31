"""Console logging for application and graph execution."""

import logging
import os
import time
from functools import wraps
from inspect import iscoroutinefunction

logger = logging.getLogger("app.agent")


def setup_logging() -> None:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def logged_node(name: str, func):
    """Log a graph node's start, duration, or failure."""

    if iscoroutinefunction(func):
        @wraps(func)
        async def async_wrapper(state):
            logger.info("-> %s", name)
            start = time.perf_counter()
            try:
                update = await func(state)
            except Exception:
                logger.exception("!! %s failed after %.1fs", name, time.perf_counter() - start)
                raise
            logger.info("<- %s (%.1fs)", name, time.perf_counter() - start)
            return update

        return async_wrapper

    @wraps(func)
    def wrapper(state):
        logger.info("-> %s", name)
        start = time.perf_counter()
        try:
            update = func(state)
        except Exception:
            logger.exception("!! %s failed after %.1fs", name, time.perf_counter() - start)
            raise
        logger.info("<- %s (%.1fs)", name, time.perf_counter() - start)
        return update

    return wrapper
