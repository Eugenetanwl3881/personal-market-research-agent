"""Local logging configuration for the market-research application."""

from __future__ import annotations

import logging
import os
import sys


DEFAULT_LOG_LEVEL = "INFO"
LOGGER_NAME = "market_research"


def _log_level_from_environment() -> int:
    """Return the configured log level, falling back safely for bad values."""
    value = os.getenv("LOG_LEVEL", DEFAULT_LOG_LEVEL).strip().upper()
    level = getattr(logging, value, None)
    if isinstance(level, int):
        return level

    # Logging should never prevent the application from starting because of a
    # typo in an optional environment variable.
    return logging.INFO


def configure_logging() -> logging.Logger:
    """Configure readable local logs and return the application logger.

    The configuration is intentionally idempotent so tests and repeated CLI
    calls do not add duplicate handlers. Logs go to stderr, leaving stdout
    available for the assistant's answer and progress output.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(_log_level_from_environment())

    if not any(getattr(handler, "_market_research_handler", False)
               for handler in logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler._market_research_handler = True  # type: ignore[attr-defined]
        handler.setFormatter(logging.Formatter(
            fmt="%(asctime)s %(levelname)s %(name)s - %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S%z",
        ))
        logger.addHandler(handler)

    # Prevent the same message from being emitted again by a root handler.
    logger.propagate = False
    return logger


def get_logger(component: str) -> logging.Logger:
    """Return a named child logger for an application component."""
    return logging.getLogger(f"{LOGGER_NAME}.{component}")
