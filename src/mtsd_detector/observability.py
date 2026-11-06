"""OpenTelemetry providers and bounded-cardinality pipeline metrics."""

from __future__ import annotations

import logging
import os
import socket
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.metrics import Observation
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import (
    ALWAYS_OFF,
    ALWAYS_ON,
    ParentBased,
    TraceIdRatioBased,
)

logger = logging.getLogger(__name__)


def _sampler_from_environment() -> Any:
    name = os.getenv("OTEL_TRACES_SAMPLER", "parentbased_always_on").lower()
    ratio = float(os.getenv("OTEL_TRACES_SAMPLER_ARG", "1.0"))
    samplers = {
        "always_on": ALWAYS_ON,
        "always_off": ALWAYS_OFF,
        "traceidratio": TraceIdRatioBased(ratio),
        "parentbased_always_on": ParentBased(ALWAYS_ON),
        "parentbased_always_off": ParentBased(ALWAYS_OFF),
        "parentbased_traceidratio": ParentBased(TraceIdRatioBased(ratio)),
    }
    try:
        return samplers[name]
    except KeyError as error:
        raise ValueError(f"unsupported OTEL_TRACES_SAMPLER={name!r}") from error


@dataclass
class TelemetryRuntime:
    """Providers owned by one service process."""

    tracer_provider: TracerProvider | None
    meter_provider: MeterProvider | None
    enabled: bool

    def shutdown(self) -> None:
        if self.tracer_provider is not None:
            self.tracer_provider.force_flush(timeout_millis=5000)
            self.tracer_provider.shutdown()
        if self.meter_provider is not None:
            self.meter_provider.force_flush(timeout_millis=5000)
            self.meter_provider.shutdown()


def configure_telemetry(service_name: str, environment: str) -> TelemetryRuntime:
    """Configure OTLP export only when explicitly enabled and an endpoint exists."""
    os.environ.setdefault("OTEL_SERVICE_NAME", service_name)
    os.environ.setdefault("APP_ENVIRONMENT", environment)
    disabled = os.getenv("OTEL_SDK_DISABLED", "true").lower() in {
        "1",
        "true",
        "yes",
    }
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if disabled or not endpoint:
        return TelemetryRuntime(None, None, False)

    version = os.getenv("OTEL_SERVICE_VERSION", "0.1.2")
    instance_id = (
        os.getenv("OTEL_SERVICE_INSTANCE_ID")
        or os.getenv("HOSTNAME")
        or socket.gethostname()
    )
    resource = Resource.create(
        {
            "service.name": os.getenv("OTEL_SERVICE_NAME", service_name),
            "service.version": version,
            "deployment.environment.name": os.getenv(
                "OTEL_DEPLOYMENT_ENVIRONMENT",
                environment,
            ),
            "service.instance.id": instance_id,
        },
    )
    exporter_timeout = float(os.getenv("OTEL_EXPORTER_OTLP_TIMEOUT", "3"))
    tracer_provider = TracerProvider(
        resource=resource,
        sampler=_sampler_from_environment(),
    )
    tracer_provider.add_span_processor(
        BatchSpanProcessor(
            OTLPSpanExporter(
                endpoint=endpoint,
                insecure=os.getenv("OTEL_EXPORTER_OTLP_INSECURE", "true").lower()
                in {"1", "true", "yes"},
                timeout=exporter_timeout,
            ),
        ),
    )
    trace.set_tracer_provider(tracer_provider)

    interval_ms = int(os.getenv("OTEL_METRIC_EXPORT_INTERVAL", "5000"))
    metric_reader = PeriodicExportingMetricReader(
        OTLPMetricExporter(
            endpoint=endpoint,
            insecure=os.getenv("OTEL_EXPORTER_OTLP_INSECURE", "true").lower()
            in {"1", "true", "yes"},
            timeout=exporter_timeout,
        ),
        export_interval_millis=interval_ms,
    )
    meter_provider = MeterProvider(
        resource=resource,
        metric_readers=[metric_reader],
    )
    metrics.set_meter_provider(meter_provider)
    logger.info(
        "OpenTelemetry configured",
        extra={
            "service_name": resource.attributes["service.name"],
            "otlp_endpoint": endpoint,
            "trace_sampler": os.getenv(
                "OTEL_TRACES_SAMPLER",
                "parentbased_always_on",
            ),
        },
    )
    return TelemetryRuntime(tracer_provider, meter_provider, True)


class PipelineMetrics:
    """Application metrics with only finite route/result/worker attributes."""

    def __init__(self, service_name: str | None = None) -> None:
        self.service_name = service_name or os.getenv(
            "OTEL_SERVICE_NAME",
            "mtsd-service",
        )
        self.is_worker = self.service_name == "mtsd-worker"
        self.worker_id = (
            os.getenv("OTEL_SERVICE_INSTANCE_ID")
            or os.getenv("HOSTNAME")
            or socket.gethostname()
        )
        delay_s = max(0.01, float(os.getenv("APP_RABBIT__INFERENCE_DELAY_S", "0.25")))
        inference_buckets = tuple(
            sorted({delay_s * factor for factor in (0.25, 0.5, 1, 2, 4, 8, 16)})
        )
        task_buckets = tuple(
            sorted(
                {
                    0.1,
                    0.25,
                    0.5,
                    1.0,
                    2.0,
                    5.0,
                    10.0,
                    30.0,
                    60.0,
                    120.0,
                    *(delay_s * factor for factor in (4, 8, 16, 32)),
                },
            )
        )
        api_buckets = tuple(
            sorted({delay_s * factor for factor in (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2)})
        )
        meter = metrics.get_meter("mtsd_detector.pipeline", "0.1.2")
        self.api_requests = meter.create_counter(
            "api_requests",
            description="HTTP requests completed by route and status code",
        )
        self.api_duration = meter.create_histogram(
            "api_request_duration_seconds",
            unit="s",
            description="HTTP request duration",
            explicit_bucket_boundaries_advisory=api_buckets,
        )
        self.source_published = meter.create_counter(
            "source_tasks_published",
            description="Tasks confirmed by RabbitMQ",
        )
        self.source_rejected = meter.create_counter(
            "source_publish_rejections",
            description="Publisher-confirm rejections caused by backpressure",
        )
        self.source_wait = meter.create_histogram(
            "source_backpressure_wait_seconds",
            unit="s",
            description="Time the batch source waits after publisher rejection",
            explicit_bucket_boundaries_advisory=inference_buckets,
        )
        self.worker_tasks = meter.create_counter(
            "worker_tasks",
            description=("Task deliveries ending in success, error, duplicate, or DLQ"),
        )
        self.worker_task_duration = meter.create_histogram(
            "worker_task_duration_seconds",
            unit="s",
            description="Time per delivery from handler entry through ACK or routing",
            explicit_bucket_boundaries_advisory=task_buckets,
        )
        self.task_completion_age = meter.create_histogram(
            "task_completion_age_seconds",
            unit="s",
            description=(
                "Age from source submission through final result or dead-letter routing"
            ),
            explicit_bucket_boundaries_advisory=task_buckets,
        )
        self.inference_duration = meter.create_histogram(
            "worker_inference_duration_seconds",
            unit="s",
            description="Model inference duration",
            explicit_bucket_boundaries_advisory=inference_buckets,
        )
        self.worker_retries = meter.create_counter(
            "worker_redeliveries",
            description="Task delivery attempts after the first attempt",
        )
        self._in_progress = 0
        if self.is_worker:
            meter.create_observable_gauge(
                "worker_tasks_in_progress",
                callbacks=[self._observe_in_progress],
                description="Tasks currently being processed by this worker",
            )
        queue_name = os.getenv("APP_RABBIT__QUEUE_NAME", "mtsd.tasks.pending")
        queue_limit = int(os.getenv("APP_RABBIT__QUEUE_MAX_LENGTH", "8"))
        meter.create_observable_gauge(
            "task_queue_max_length",
            callbacks=[
                lambda _options: [
                    Observation(queue_limit, {"queue": queue_name}),
                ],
            ],
            description="Configured x-max-length for the task queue",
        )
        try:
            import psutil

            process = psutil.Process()

            def observe_rss(_options: Any) -> Iterable[Observation]:
                attributes = {"worker_id": self.worker_id} if self.is_worker else {}
                yield Observation(
                    process.memory_info().rss,
                    attributes,
                )

            meter.create_observable_gauge(
                "process_memory_bytes",
                callbacks=[observe_rss],
                unit="By",
                description="Resident memory of this service process",
            )
        except ImportError:  # pragma: no cover - dependency is required in runtime
            logger.warning("psutil is unavailable; process memory metric is disabled")

    def _observe_in_progress(self, _options: Any) -> Iterable[Observation]:
        if self.is_worker:
            yield Observation(self._in_progress, {"worker_id": self.worker_id})

    def request(
        self,
        route: str,
        method: str,
        status_code: int,
        seconds: float,
    ) -> None:
        attributes = {
            "route": route,
            "method": method,
            "status_code": str(status_code),
        }
        self.api_requests.add(1, attributes)
        self.api_duration.record(seconds, {"route": route, "method": method})

    def published(self) -> None:
        self.source_published.add(1)

    def rejected(self) -> None:
        self.source_rejected.add(1)

    def backpressure_waited(self, seconds: float) -> None:
        self.source_wait.record(seconds)

    def task_started(self) -> None:
        if self.is_worker:
            self._in_progress += 1

    def task_finished(
        self,
        result: str,
        seconds: float,
        completion_age_s: float | None = None,
    ) -> None:
        if not self.is_worker:
            return
        self._in_progress = max(0, self._in_progress - 1)
        self.worker_tasks.add(1, {"result": result, "worker_id": self.worker_id})
        self.worker_task_duration.record(seconds, {"worker_id": self.worker_id})
        if completion_age_s is not None and result in {"ok", "dlq"}:
            self.task_completion_age.record(
                completion_age_s,
                {"result": result, "worker_id": self.worker_id},
            )

    def inference_finished(self, seconds: float) -> None:
        if self.is_worker:
            self.inference_duration.record(seconds, {"worker_id": self.worker_id})

    def redelivered(self) -> None:
        if self.is_worker:
            self.worker_retries.add(1, {"worker_id": self.worker_id})
