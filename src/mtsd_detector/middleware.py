"""Request logging middleware."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from typing import Any

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

logger = logging.getLogger(__name__)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: Any, *, metrics: Any = None) -> None:
        super().__init__(app)
        self.metrics = metrics

    async def dispatch(
        self,
        request: Request,
        call_next: Callable,
    ) -> Response:
        request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
        request.state.request_id = request_id
        started = time.perf_counter()
        response: Response | None = None
        try:
            response = await call_next(request)
            return response
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 3)
            status = response.status_code if response is not None else 500
            route = getattr(request.scope.get("route"), "path", "unmatched")
            if self.metrics is not None:
                self.metrics.request(
                    route,
                    request.method,
                    status,
                    duration_ms / 1000,
                )
            log = (
                logger.debug
                if request.url.path
                in {
                    "/healthz",
                    "/api/v1/health",
                    "/metrics",
                }
                else logger.info
            )
            log(
                "request completed",
                extra={
                    "request_id": request_id,
                    "task_id": getattr(request.state, "task_id", None),
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": status,
                    "duration_ms": duration_ms,
                },
            )
            if response is not None:
                response.headers["X-Request-ID"] = request_id
