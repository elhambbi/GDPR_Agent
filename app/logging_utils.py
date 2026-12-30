"""Console logging for application and graph execution."""

import logging
import os
import time
from functools import wraps

logger = logging.getLogger("app.agent")


def setup_logging() -> None:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def logged_node(name: str, func):
    """Log a graph node's start, duration, or failure."""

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
