"""Unit tests for the FastStream worker using the in-memory Rabbit harness."""

from __future__ import annotations

import asyncio
import base64
import time
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock

import pytest
from faststream.rabbit import RabbitBroker
from faststream.rabbit.testing import TestRabbitBroker
from pamqp import commands

from mtsd_detector.config import (
    DatabaseSettings,
    MLflowSettings,
    RabbitSettings,
    Settings,
)
from mtsd_detector.services.model import LoadedModel
from mtsd_detector.task_types import DetectionTask, task_queue
from mtsd_detector.task_worker import build_worker


class FakeStore:
    def __init__(self) -> None:
        self.done: set[str] = set()
        self.completed: list[str] = []
        self.failed: list[str] = []

    async def get(self, task_id: str) -> Any:
        if task_id not in self.done:
            return None
        return type(
            "Record",
            (),
            {"status": type("Status", (), {"value": "DONE"})()},
        )()

    async def mark_processing(self, task_id: str, attempt: int) -> None:
        del task_id, attempt

    async def complete(
        self,
        task: DetectionTask,
        result: dict[str, Any],
        attempt: int,
    ) -> None:
        del result, attempt
        self.done.add(task.task_id)
        self.completed.append(task.task_id)

    async def fail(self, task: DetectionTask, error: str, attempt: int) -> None:
        del error, attempt
        self.failed.append(task.task_id)


class FakeModel:
    model_uri = "models:/mtsd20-detector@champion"

    async def detect_async(
        self,
        image_bytes: bytes,
        confidence: float,
        iou_threshold: float,
        max_detections: int,
    ) -> tuple[list[dict[str, Any]], tuple[int, int], float]:
        await asyncio.sleep(0.01)
        assert image_bytes == b"image" * 8
        assert confidence == 0.05
        assert iou_threshold == 0.5
        assert max_detections == 50
        return [], (1, 1), 2.0


class FailingModel(FakeModel):
    async def detect_async(
        self,
        image_bytes: bytes,
        confidence: float,
        iou_threshold: float,
        max_detections: int,
    ) -> tuple[list[dict[str, Any]], tuple[int, int], float]:
        del image_bytes, confidence, iou_threshold, max_detections
        raise RuntimeError("synthetic inference failure")


class FakePublisher:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def publish(self, **kwargs: Any) -> commands.Basic.Ack:
        self.calls.append(kwargs)
        return commands.Basic.Ack(delivery_tag=1)


class FakeMessage:
    def __init__(self, headers: dict[str, Any] | None = None) -> None:
        self.headers = headers or {}
        self.message_id = "malformed-message"
        self.ack = AsyncMock()


def _settings() -> Settings:
    return Settings(
        database=DatabaseSettings(url="postgresql://unused"),
        mlflow=MLflowSettings(tracking_uri="http://mlflow"),
        rabbit=RabbitSettings(
            url="amqp://unused",
            queue_max_length=2,
            prefetch_count=1,
            worker_concurrency=1,
            inference_delay_s=0,
        ),
    )


@pytest.mark.asyncio
async def test_worker_acks_after_idempotent_result_with_test_rabbit_broker() -> None:
    broker = RabbitBroker()
    store = FakeStore()
    build_worker(_settings(), store=store, model=FakeModel(), broker=broker)
    task = DetectionTask(
        task_id="task-success-1",
        image_base64=base64.b64encode(b"image" * 8).decode(),
        submitted_at=datetime.now(UTC),
    )

    async with TestRabbitBroker(broker):
        ticks = 0

        async def heartbeat() -> None:
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0)

        heartbeat_task = asyncio.create_task(heartbeat())
        await broker.publish(
            task.model_dump(mode="json"),
            queue=task_queue(max_length=2),
        )
        heartbeat_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await heartbeat_task

    assert store.completed == [task.task_id]
    assert store.failed == []
    assert ticks > 0


@pytest.mark.asyncio
async def test_duplicate_done_delivery_is_not_counted_as_new_completion() -> None:
    from mtsd_detector.task_worker import WorkerRuntime

    class Metrics:
        def __init__(self) -> None:
            self.results: list[str] = []

        def task_started(self) -> None:
            pass

        def task_finished(
            self,
            result: str,
            _seconds: float,
            _completion_age_s: float | None = None,
        ) -> None:
            self.results.append(result)

        def redelivered(self) -> None:
            pass

    task = DetectionTask(
        task_id="duplicate-done-task",
        image_base64=base64.b64encode(b"image" * 8).decode(),
        submitted_at=datetime.now(UTC),
    )
    store = FakeStore()
    store.done.add(task.task_id)
    metrics = Metrics()
    runtime = WorkerRuntime(
        _settings(),
        store=store,
        model=FakeModel(),
        metrics=metrics,  # type: ignore[arg-type]
    )
    message = FakeMessage()

    await runtime.handle(task.model_dump(mode="json"), message)  # type: ignore[arg-type]

    message.ack.assert_awaited_once()
    assert metrics.results == ["duplicate"]
    assert store.completed == []


@pytest.mark.asyncio
async def test_loaded_model_moves_blocking_inference_off_event_loop() -> None:
    class BlockingDetector:
        def predict(self, _payload: Any) -> list[dict[str, Any]]:
            time.sleep(0.05)
            return [{"detections": [], "image_width": 1, "image_height": 1}]

    model = LoadedModel(
        model=BlockingDetector(),
        model_uri="models:/mtsd20-detector@champion",
        model_version="1",
        loaded_at="2026-01-01T00:00:00+00:00",
    )
    ticks = 0

    async def heartbeat() -> None:
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0)

    heartbeat_task = asyncio.create_task(heartbeat())
    result = await model.detect_async(b"image", 0.05, 0.5, 50)
    heartbeat_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await heartbeat_task

    assert result["detections"] == []
    assert ticks > 10


@pytest.mark.asyncio
async def test_worker_rejects_prefetch_not_equal_to_concurrency() -> None:
    settings = _settings()
    settings.rabbit.prefetch_count = 2
    settings.rabbit.worker_concurrency = 1
    with pytest.raises(ValueError, match="prefetch_count"):
        build_worker(
            settings,
            store=FakeStore(),
            model=FakeModel(),
            broker=RabbitBroker(),
        )


@pytest.mark.asyncio
async def test_worker_routes_exhausted_failure_to_dlq() -> None:
    from mtsd_detector.task_worker import WorkerRuntime

    settings = _settings()
    settings.rabbit.max_retries = 0
    publisher = FakePublisher()
    store = FakeStore()
    runtime = WorkerRuntime(
        settings,
        store=store,
        model=FailingModel(),
        publisher=publisher,
    )
    task = DetectionTask(
        task_id="task-failure-1",
        image_base64=base64.b64encode(b"image" * 8).decode(),
        submitted_at=datetime.now(UTC),
    )
    message = FakeMessage()

    await runtime.handle(task.model_dump(mode="json"), message)  # type: ignore[arg-type]

    assert publisher.calls[0]["queue"].name == "mtsd.tasks.dlq"
    assert store.failed == [task.task_id]
    message.ack.assert_awaited_once()


@pytest.mark.asyncio
async def test_worker_republishes_transient_failure_with_incremented_attempt() -> None:
    from mtsd_detector.task_worker import WorkerRuntime

    settings = _settings()
    settings.rabbit.max_retries = 1
    settings.rabbit.retry_backoff_s = 0
    publisher = FakePublisher()
    runtime = WorkerRuntime(
        settings,
        store=FakeStore(),
        model=FailingModel(),
        publisher=publisher,
    )
    task = DetectionTask(
        task_id="task-retry-1",
        image_base64=base64.b64encode(b"image" * 8).decode(),
        submitted_at=datetime.now(UTC),
    )
    message = FakeMessage()

    await runtime.handle(task.model_dump(mode="json"), message)  # type: ignore[arg-type]

    assert publisher.calls[0]["queue"].name == "mtsd.tasks.pending"
    assert publisher.calls[0]["headers"] == {
        "x-retry-count": 1,
        "task_id": "task-retry-1",
    }
    message.ack.assert_awaited_once()


@pytest.mark.asyncio
async def test_retry_publish_rejection_is_bounded_and_falls_back_to_dlq() -> None:
    from mtsd_detector.task_worker import WorkerRuntime

    class FullTaskQueuePublisher:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def publish(
            self, **kwargs: Any
        ) -> commands.Basic.Ack | commands.Basic.Nack:
            self.calls.append(kwargs)
            if kwargs["queue"].name == "mtsd.tasks.pending":
                return commands.Basic.Nack(delivery_tag=1, requeue=False)
            return commands.Basic.Ack(delivery_tag=1)

    settings = _settings()
    settings.rabbit.max_retries = 1
    settings.rabbit.retry_backoff_s = 0
    publisher = FullTaskQueuePublisher()
    store = FakeStore()
    runtime = WorkerRuntime(
        settings,
        store=store,
        model=FailingModel(),
        publisher=publisher,
    )
    task = DetectionTask(
        task_id="task-retry-handoff-full",
        image_base64=base64.b64encode(b"image" * 8).decode(),
        submitted_at=datetime.now(UTC),
    )
    message = FakeMessage()

    await runtime.handle(task.model_dump(mode="json"), message)  # type: ignore[arg-type]

    assert [call["queue"].name for call in publisher.calls] == [
        "mtsd.tasks.pending",
        "mtsd.tasks.pending",
        "mtsd.tasks.dlq",
    ]
    assert store.failed == [task.task_id]
    message.ack.assert_awaited_once()
