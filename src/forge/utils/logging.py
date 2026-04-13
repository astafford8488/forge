"""Structured logging with rich console output."""

from __future__ import annotations

import logging
import sys
from typing import Any

from rich.console import Console
from rich.logging import RichHandler

_console = Console()
_configured = False


def setup_logging(level: str = "INFO") -> None:
    """Configure structured logging with Rich."""
    global _configured
    if _configured:
        return

    handler = RichHandler(
        console=_console,
        show_time=True,
        show_path=False,
        markup=True,
    )
    handler.setFormatter(logging.Formatter("%(message)s"))

    root = logging.getLogger("forge")
    root.setLevel(getattr(logging, level.upper()))
    root.addHandler(handler)
    _configured = True


class StructuredLogger:
    """Logger that supports structured key-value pairs."""

    def __init__(self, name: str) -> None:
        setup_logging()
        self._logger = logging.getLogger(f"forge.{name}")

    def _format(self, msg: str, **kwargs: Any) -> str:
        if kwargs:
            pairs = " ".join(f"{k}={v}" for k, v in kwargs.items() if v is not None)
            return f"{msg} | {pairs}"
        return msg

    def info(self, msg: str, **kwargs: Any) -> None:
        self._logger.info(self._format(msg, **kwargs))

    def warning(self, msg: str, **kwargs: Any) -> None:
        self._logger.warning(self._format(msg, **kwargs))

    def error(self, msg: str, **kwargs: Any) -> None:
        self._logger.error(self._format(msg, **kwargs))

    def debug(self, msg: str, **kwargs: Any) -> None:
        self._logger.debug(self._format(msg, **kwargs))


def get_logger(name: str) -> StructuredLogger:
    return StructuredLogger(name)
