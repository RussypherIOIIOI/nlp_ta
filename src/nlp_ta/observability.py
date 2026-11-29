"""Structured JSON logging with trace IDs and no transcript content.

Log calls in this package pass a fixed event name and allow-listed fields
only. The formatter enforces that: it ignores %-style arguments, emits only
the fields in _FIELDS, and reports an exception by its type alone, because
exception messages (pydantic's in particular) can quote input values.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import IO, Any

LOGGER_NAME = "nlp_ta"

_FIELDS = (
    "trace_id",
    "stage",
    "status",
    "duration_ms",
    "code",
    "provider",
    "source_format",
    "segments",
    "language",
    "tier",
    "redactions",
    "error_type",
)


def get_logger(name: str = LOGGER_NAME) -> logging.Logger:
    return logging.getLogger(name)


def _safe(value: Any) -> Any:
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    return str(value)


class JsonFormatter(logging.Formatter):
    """One JSON object per line: time, level, logger, event and allowed fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            # The event name is the unformatted message; arguments are dropped.
            "event": str(record.msg),
        }
        for field in _FIELDS:
            if hasattr(record, field):
                payload[field] = _safe(getattr(record, field))
        if record.exc_info and record.exc_info[0] is not None:
            payload["error_type"] = record.exc_info[0].__name__
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def configure_logging(level: str | int = "INFO", stream: IO[str] | None = None) -> logging.Handler:
    """Send this package's logs to `stream` (stderr by default) as JSON lines."""
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(JsonFormatter())
    logger = get_logger()
    for existing in list(logger.handlers):
        if isinstance(existing.formatter, JsonFormatter):
            logger.removeHandler(existing)
    logger.addHandler(handler)
    logger.setLevel(level.upper() if isinstance(level, str) else level)
    logger.propagate = False
    return handler
