"""External task boundary with load shedding and status polling."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request, Response, status
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from mtsd_detector.logging import bind_task_id, reset_task_id
from mtsd_detector.task_source import PublishRejected, TaskSource
from mtsd_detector.task_store import TaskStore
from mtsd_detector.task_types import TaskAccepted, TaskResult, TaskSubmission

logger = logging.getLogger(__name__)
tracer = trace.get_tracer("mtsd_detector.api.tasks")
router = APIRouter(prefix="/api/v1", tags=["tasks"])
legacy_router = APIRouter(tags=["tasks"])


@router.post(
    "/tasks",
    response_model=TaskAccepted,
    status_code=status.HTTP_202_ACCEPTED,
)
async def submit_task(
    payload: TaskSubmission,
    request: Request,
    response: Response,
) -> TaskAccepted:
    """Submit one task without waiting for inference.

    RabbitMQ's publisher-confirm NACK is translated directly to 503. This is
    load shedding at the system boundary: the external caller cannot be
    slowed by our internal queue, so the request is rejected and can retry.
    """
    source: TaskSource | None = getattr(request.app.state, "task_source", None)
    if source is None:
        response.headers["Retry-After"] = "1"
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="task pipeline is not accepting work",
            headers={"Retry-After": "1"},
        )
    task = payload.to_task()
    request.state.task_id = task.task_id
    token = bind_task_id(task.task_id)
    try:
        with tracer.start_as_current_span("task.submit") as span:
            span.set_attribute("task.id", task.task_id)
            try:
                accepted = await source.submit(task)
            except PublishRejected as error:
                span.record_exception(error)
                span.set_status(
                    Status(StatusCode.ERROR, "RabbitMQ rejected publish"),
                )
                retry_after = str(source.settings.effective_retry_after_s)
                logger.warning(
                    "task rejected because the broker queue is full",
                    extra={"task_id": task.task_id, "status_code": 503},
                )
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="task queue is full; retry later",
                    headers={"Retry-After": retry_after},
                ) from error
            except Exception as error:
                span.record_exception(error)
                span.set_status(
                    Status(StatusCode.ERROR, "task broker is unavailable"),
                )
                retry_after = str(source.settings.effective_retry_after_s)
                logger.exception(
                    "task submission failed",
                    extra={
                        "task_id": task.task_id,
                        "error_type": type(error).__name__,
                    },
                )
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="task broker is unavailable; retry later",
                    headers={"Retry-After": retry_after},
                ) from error
        logger.info("task accepted", extra={"task_id": task.task_id})
        return accepted
    finally:
        reset_task_id(token)


@router.get("/tasks/{task_id}", response_model=TaskResult)
async def get_task(task_id: str, request: Request) -> TaskResult:
    """Return one durable task state or result."""
    store: TaskStore | None = getattr(request.app.state, "task_store", None)
    if store is None:
        raise HTTPException(status_code=503, detail="task store is unavailable")
    task = await store.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="task not found")
    return task


# The old coursework endpoint remains a compatibility alias, but now submits
# asynchronous work instead of pretending to perform synchronous inference.
router.add_api_route(
    "/process",
    submit_task,
    methods=["POST"],
    response_model=TaskAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    include_in_schema=False,
)
legacy_router.add_api_route(
    "/process",
    submit_task,
    methods=["POST"],
    response_model=TaskAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    include_in_schema=False,
)
