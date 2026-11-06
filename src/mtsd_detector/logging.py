"""Structured JSON logging to stdout (stdlib only)."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from contextvars import ContextVar, Token
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace

task_id_context: ContextVar[str | None] = ContextVar("task_id", default=None)


def bind_task_id(task_id: str) -> Token[str | None]:
    """Bind task identity to logs emitted in the current async context."""
    return task_id_context.set(task_id)


def reset_task_id(token: Token[str | None]) -> None:
    task_id_context.reset(token)


_DSN_PATTERN = re.compile(r"(://[^:/@\s]+:)[^@/\s]+(@)")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        span_context = trace.get_current_span().get_span_context()
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "service": os.getenv("OTEL_SERVICE_NAME", record.name.split(".")[0]),
            "env": os.getenv("APP_ENVIRONMENT", "development"),
            "message": _DSN_PATTERN.sub(r"\1[REDACTED]\2", record.getMessage()),
        }
        for key in (
            "request_id",
            "task_id",
            "trace_id",
            "span_id",
            "method",
            "path",
            "status_code",
            "duration_ms",
            "component",
            "latency_ms",
            "model_uri",
            "model_version",
            "model_alias",
            "attempt",
            "delivery_attempt",
            "queue",
            "queue_max_length",
            "prefetch_count",
            "worker_concurrency",
            "wait_seconds",
            "error_type",
            "service_name",
            "otlp_endpoint",
            "trace_sampler",
            "handoff_attempt",
            "published_count",
        ):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if task_id_context.get() is not None:
            payload["task_id"] = task_id_context.get()
        if span_context.is_valid:
            payload.setdefault("trace_id", f"{span_context.trace_id:032x}")
            payload.setdefault("span_id", f"{span_context.span_id:016x}")
        if record.exc_info:
            payload["exception"] = {
                "type": record.exc_info[0].__name__ if record.exc_info[0] else "Error",
                "stacktrace": _DSN_PATTERN.sub(
                    r"\1[REDACTED]\2",
                    self.formatException(record.exc_info),
                ),
            }
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    root.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    root.setLevel(level.upper())
    # Quiet noisy libs a bit
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
