"""Console logging: one line per graph node, with timing and a short summary of its result."""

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


def _summarize(update: dict) -> str:
    parts = []
    for key, value in update.items():
        if key == "documents":
            value = [doc.metadata.get("citation", "?") for doc in value]
        elif key == "messages":
            value = f"+{len(value)}"
        elif isinstance(value, str) and len(value) > 120:
            value = value[:120].replace("\n", " ") + "..."
        parts.append(f"{key}={value!r}")
    return ", ".join(parts)


def logged_node(name: str, func):
    """Wrap a graph node so its start, duration and result (or failure) are logged."""

    @wraps(func)
    def wrapper(state):
        logger.info("-> %s", name)
        start = time.perf_counter()
        try:
            update = func(state)
        except Exception:
            logger.exception("!! %s failed after %.1fs", name, time.perf_counter() - start)
            raise
        logger.info("<- %s (%.1fs) %s", name, time.perf_counter() - start, _summarize(update))
        return update

    return wrapper
