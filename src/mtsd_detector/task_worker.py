"""FastStream worker for RabbitMQ-backed MTSD inference tasks."""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
from datetime import UTC, datetime
from typing import Any

from aiormq.exceptions import DeliveryError
from faststream import FastStream
from faststream.middlewares.acknowledgement.config import AckPolicy
from faststream.rabbit import RabbitBroker, RabbitMessage
from faststream.rabbit.opentelemetry import RabbitTelemetryMiddleware
from opentelemetry import metrics as otel_metrics
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from mtsd_detector.config import Settings, get_settings
from mtsd_detector.logging import bind_task_id, reset_task_id, setup_logging
from mtsd_detector.observability import PipelineMetrics, configure_telemetry
from mtsd_detector.services.health import create_pool
from mtsd_detector.services.model import LoadedModel, load_registry_model
from mtsd_detector.task_source import PublishRejected
from mtsd_detector.task_store import TaskStore
from mtsd_detector.task_types import (
    DetectionTask,
    dead_letter_queue,
    task_queue,
)

logger = logging.getLogger(__name__)
tracer = trace.get_tracer("mtsd_detector.task_worker")


class PrefetchRabbitBroker(RabbitBroker):
    """Rabbit broker that applies AMQP QoS before subscribers start."""

    def __init__(self, *args: Any, prefetch_count: int, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.prefetch_count = prefetch_count

    async def _connect(self) -> Any:
        connection = await super()._connect()
        if self._channel is None:  # pragma: no cover - guarded by RabbitBroker
            raise RuntimeError("RabbitMQ channel was not created")
        await self._channel.set_qos(prefetch_count=self.prefetch_count)
        return connection


class WorkerRuntime:
    """State owned by one worker process and initialized exactly once."""

    def __init__(
        self,
        settings: Settings,
        *,
        store: TaskStore | None = None,
        model: LoadedModel | None = None,
        publisher: Any = None,
        metrics: PipelineMetrics | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.model = model
        self.publisher = publisher
        self.metrics = metrics or PipelineMetrics()
        self.semaphore = asyncio.Semaphore(settings.rabbit.worker_concurrency)
        self.pool: Any = None

    async def initialize(self) -> None:
        """Open dependencies and load the MLflow alias before consuming."""
        if self.settings.rabbit.url is None:
            raise RuntimeError("APP_RABBIT__URL is required for mtsd-worker")
        if self.store is None:
            self.pool = await create_pool(
                dsn=self.settings.database.url,
                min_size=self.settings.database.pool_min_size,
                max_size=self.settings.database.pool_max_size,
                timeout=self.settings.database.connect_timeout_s,
            )
            self.store = TaskStore(self.pool)
            await self.store.initialize()
        if self.model is None:
            self.model = load_registry_model(
                tracking_uri=self.settings.mlflow.tracking_uri,
                model_name=self.settings.mlflow.model_name,
                model_alias=self.settings.mlflow.model_alias,
            )
        if self.model is None:
            raise RuntimeError("worker could not load model from MLflow alias")
        logger.info(
            "worker initialized",
            extra={
                "model_uri": self.model.model_uri,
                "model_alias": self.settings.mlflow.model_alias,
                "model_version": self.model.model_version,
                "queue": self.settings.rabbit.queue_max_length,
                "prefetch_count": self.settings.rabbit.prefetch_count,
                "worker_concurrency": self.settings.rabbit.worker_concurrency,
            },
        )

    async def close(self) -> None:
        logger.info("graceful shutdown started", extra={"component": "worker"})
        if self.pool is not None:
            await self.pool.close()
            self.pool = None
        logger.info("graceful shutdown completed", extra={"component": "worker"})

    async def handle(
        self,
        raw_payload: dict[str, Any],
        message: RabbitMessage,
    ) -> None:
        """Process once, persist before ACK, or route after bounded retries."""
        headers = message.headers or {}
        attempt = int(headers.get("x-retry-count", 0))
        task_id = str(
            raw_payload.get("task_id", headers.get("task_id", message.message_id)),
        )
        task_started_at = time.perf_counter()
        task_submitted_at = None
        token = bind_task_id(task_id)
        self.metrics.task_started()
        outcome = "error"
        process_span = trace.get_current_span()
        if process_span.is_recording():
            process_span.set_attribute("task.id", task_id)
            process_span.set_attribute("task.attempt", attempt + 1)
        if attempt > 0:
            self.metrics.redelivered()
        try:
            async with self.semaphore:
                try:
                    task = DetectionTask.model_validate(raw_payload)
                    task_submitted_at = task.submitted_at
                except Exception as error:
                    logger.error(
                        "invalid task payload; moving to DLQ",
                        extra={
                            "task_id": task_id,
                            "attempt": attempt + 1,
                            "error_type": type(error).__name__,
                        },
                    )
                    await self._dead_letter(
                        raw_payload,
                        message,
                        task_id=task_id,
                        error=f"invalid task: {type(error).__name__}",
                        attempt=attempt,
                    )
                    outcome = "dlq"
                    return

                assert self.store is not None
                existing = await self.store.get(task.task_id)
                if existing is not None and existing.status.value == "DONE":
                    await message.ack()
                    # This delivery was completed previously. Keep it out of
                    # successful-task and end-to-end completion metrics.
                    outcome = "duplicate"
                    return

                await self.store.mark_processing(task.task_id, attempt)
                try:
                    if self.settings.rabbit.inference_delay_s:
                        await asyncio.sleep(self.settings.rabbit.inference_delay_s)
                    assert self.model is not None
                    inference_started = time.perf_counter()
                    with tracer.start_as_current_span(
                        "inference",
                    ) as inference_span:
                        inference_span.set_attribute(
                            "model.alias",
                            self.settings.mlflow.model_alias,
                        )
                        inference_span.set_attribute(
                            "model.version",
                            getattr(self.model, "model_version", None) or "unknown",
                        )
                        inference_span.set_attribute("task.id", task.task_id)
                        try:
                            inference_result = await self.model.detect_async(
                                _decode_image(task.image_base64),
                                task.confidence,
                                task.iou_threshold,
                                task.max_detections,
                            )
                        except Exception as error:
                            inference_span.record_exception(error)
                            inference_span.set_status(
                                Status(StatusCode.ERROR, str(error)[:200]),
                            )
                            raise
                    self.metrics.inference_finished(
                        time.perf_counter() - inference_started,
                    )
                    if isinstance(inference_result, dict):
                        result = inference_result
                    else:
                        detections, image_size, inference_ms = inference_result
                        result = {
                            "detections": detections,
                            "image_width": image_size[0],
                            "image_height": image_size[1],
                            "inference_ms": inference_ms,
                        }
                    with tracer.start_as_current_span("db.write.result") as db_span:
                        db_span.set_attribute("task.id", task.task_id)
                        await self.store.complete(task, result, attempt)
                    await message.ack()
                    outcome = "ok"
                except Exception as error:
                    process_span = trace.get_current_span()
                    process_span.record_exception(error)
                    process_span.set_status(
                        Status(StatusCode.ERROR, str(error)[:200]),
                    )
                    logger.exception(
                        "task processing failed",
                        extra={
                            "task_id": task.task_id,
                            "attempt": attempt + 1,
                            "error_type": type(error).__name__,
                        },
                    )
                    sent_to_dlq = await self._handle_failure(
                        task,
                        raw_payload,
                        message,
                        error,
                        attempt,
                    )
                    outcome = "dlq" if sent_to_dlq else "error"
        finally:
            self.metrics.task_finished(
                outcome,
                time.perf_counter() - task_started_at,
                None
                if task_submitted_at is None
                else max(
                    0.0,
                    (datetime.now(UTC) - task_submitted_at).total_seconds(),
                ),
            )
            if outcome == "ok":
                logger.info(
                    "task processing completed",
                    extra={
                        "task_id": task_id,
                        "attempt": attempt + 1,
                        "result": "DONE",
                    },
                )
            elif outcome == "dlq":
                logger.error(
                    "task processing dead-lettered",
                    extra={"task_id": task_id, "attempt": attempt + 1},
                )
            reset_task_id(token)

    async def _handle_failure(
        self,
        task: DetectionTask,
        raw_payload: dict[str, Any],
        message: RabbitMessage,
        error: Exception,
        attempt: int,
    ) -> bool:
        if attempt < self.settings.rabbit.max_retries:
            for handoff_attempt in range(self.settings.rabbit.max_retries + 1):
                if self.settings.rabbit.retry_backoff_s:
                    await asyncio.sleep(
                        self.settings.rabbit.retry_backoff_s
                        * (2 ** (attempt + handoff_attempt)),
                    )
                try:
                    await self._publish_confirmed(
                        raw_payload,
                        queue=task_queue(
                            max_length=self.settings.rabbit.queue_max_length,
                            name=self.settings.rabbit.queue_name,
                            bounded=self.settings.rabbit.bounded_queue,
                        ),
                        headers={
                            "x-retry-count": attempt + 1,
                            "task_id": task.task_id,
                        },
                        message_id=task.task_id,
                    )
                    await message.ack()
                    return False
                except PublishRejected as publish_error:
                    logger.warning(
                        "retry publish rejected",
                        extra={
                            "task_id": task.task_id,
                            "handoff_attempt": handoff_attempt + 1,
                        },
                    )
                    if handoff_attempt == self.settings.rabbit.max_retries:
                        await self._dead_letter(
                            raw_payload,
                            message,
                            task_id=task.task_id,
                            error=(
                                f"retry handoff rejected after bounded attempts: "
                                f"{publish_error}; inference error: {error}"
                            ),
                            attempt=attempt,
                            task=task,
                        )
                        return True
        await self._dead_letter(
            raw_payload,
            message,
            task_id=task.task_id,
            error=str(error),
            attempt=attempt,
            task=task,
        )
        return True

    async def _dead_letter(
        self,
        raw_payload: dict[str, Any],
        message: RabbitMessage,
        *,
        task_id: str,
        error: str,
        attempt: int,
        task: DetectionTask | None = None,
    ) -> None:
        await self._publish_confirmed(
            raw_payload,
            queue=dead_letter_queue(),
            headers={
                "x-error": error[:1000],
                "x-retry-count": attempt,
                "task_id": task_id,
            },
            message_id=task_id,
        )
        if task is not None and self.store is not None:
            await self.store.fail(task, error, attempt)
        # The DLQ copy is durable before the source delivery is acknowledged.
        await message.ack()
        logger.error(
            "task moved to dead-letter queue",
            extra={
                "task_id": task_id,
                "attempt": attempt + 1,
                "queue": "mtsd.tasks.dlq",
            },
        )

    async def _publish_confirmed(
        self,
        payload: dict[str, Any],
        *,
        queue: Any,
        headers: dict[str, Any],
        message_id: str,
    ) -> None:
        try:
            confirmation = await self.publisher.publish(
                message=payload,
                queue=queue,
                mandatory=True,
                persist=True,
                message_id=message_id,
                headers=headers,
                timeout=self.settings.rabbit.publish_confirm_timeout_s,
            )
        except DeliveryError as error:
            raise PublishRejected(str(error)) from error
        from pamqp import commands

        if not isinstance(confirmation, commands.Basic.Ack):
            raise PublishRejected(f"publish was not confirmed: {confirmation!r}")


def _decode_image(value: str) -> bytes:
    import base64

    return base64.b64decode(value, validate=True)


def build_worker(
    settings: Settings,
    *,
    store: TaskStore | None = None,
    model: LoadedModel | None = None,
    broker: RabbitBroker | None = None,
    metrics: PipelineMetrics | None = None,
) -> tuple[FastStream, WorkerRuntime]:
    """Build a FastStream application, also convenient for TestRabbitBroker."""
    if settings.rabbit.prefetch_count != settings.rabbit.worker_concurrency:
        raise ValueError(
            "prefetch_count must equal worker_concurrency: each delivery occupies "
            "one executor slot and one unacked slot",
        )
    if broker is None:
        if settings.rabbit.url is None:
            raise RuntimeError("APP_RABBIT__URL is required for mtsd-worker")
        broker = PrefetchRabbitBroker(
            settings.rabbit.url,
            graceful_timeout=settings.rabbit.graceful_timeout_s,
            prefetch_count=settings.rabbit.prefetch_count,
            middlewares=(
                RabbitTelemetryMiddleware(
                    tracer_provider=trace.get_tracer_provider(),
                    meter_provider=otel_metrics.get_meter_provider(),
                ),
            ),
        )
    runtime = WorkerRuntime(settings, store=store, model=model, metrics=metrics)
    # Also set this eagerly for TestRabbitBroker, which starts subscribers
    # without executing FastStream application hooks.
    runtime.publisher = broker
    app = FastStream(broker)

    @app.on_startup
    async def startup() -> None:
        await runtime.initialize()
        runtime.publisher = broker

    @app.after_shutdown
    async def shutdown() -> None:
        await runtime.close()

    @app.after_startup
    async def declare_dlq() -> None:
        await broker.declare_queue(dead_letter_queue())

    @broker.subscriber(
        task_queue(
            max_length=settings.rabbit.queue_max_length,
            name=settings.rabbit.queue_name,
            bounded=settings.rabbit.bounded_queue,
        ),
        ack_policy=AckPolicy.MANUAL,
    )
    async def process_task(
        payload: dict[str, Any],
        message: RabbitMessage,
    ) -> None:
        await runtime.handle(payload, message)

    return app, runtime


def main() -> None:
    import asyncio

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args()
    settings = get_settings()
    setup_logging(args.log_level or settings.log_level)
    telemetry = configure_telemetry("mtsd-worker", settings.environment)
    app, _ = build_worker(
        settings,
        metrics=PipelineMetrics("mtsd-worker"),
    )

    async def run() -> None:
        try:
            await app.run()
        finally:
            telemetry.shutdown()

    asyncio.run(run())
