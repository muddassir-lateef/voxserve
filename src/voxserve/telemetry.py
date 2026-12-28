"""Tracing: one trace per turn, sent to a collector and to flat CSV files.

Every process that handles part of a turn writes its own spans, joined by trace
ID. Model replicas record when they really stopped, which is the only honest
way to measure how long an interruption takes.
"""

import csv
import os
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Span, Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

type Carrier = Mapping[str, str]
"""A W3C `traceparent` header, passed along with each model request."""

COLUMNS = (
    "trace_id", "span_id", "parent_id", "service", "name", "start_ns", "duration_ms", "status",
    "backend", "model_id", "replica_id", "batch_size", "concurrency",
    "turn", "outcome", "cancelled", "first_partial_supported", "tokens",
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class ServedBy:
    """Who did the work, and under what load. Attached to every span."""

    backend: str
    model_id: str
    replica_id: str
    batch_size: int = 1
    concurrency: int = 1


@dataclass(frozen=True, slots=True)
class Served[T]:
    value: T
    by: ServedBy


class CsvSpanExporter(SpanExporter):
    """Append spans to one file per process, so nothing needs locking across processes."""

    def __init__(self, directory: Path, service: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._path = directory / f"{service}-{os.getpid()}-{time.time_ns()}.csv"
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        with self._lock, self._path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, COLUMNS)
            if f.tell() == 0:
                writer.writeheader()
            writer.writerows(_row(span) for span in spans)
        return SpanExportResult.SUCCESS


def _row(span: ReadableSpan) -> dict[str, object]:
    assert span.context and span.start_time and span.end_time
    attributes = span.attributes or {}
    return {
        **{name: attributes.get(name, "") for name in COLUMNS},
        "trace_id": f"{span.context.trace_id:032x}",
        "span_id": f"{span.context.span_id:016x}",
        "parent_id": f"{span.parent.span_id:016x}" if span.parent else "",
        "service": span.resource.attributes.get("service.name", ""),
        "name": span.name,
        "start_ns": span.start_time,
        "duration_ms": round((span.end_time - span.start_time) / 1e6, 3),
        "status": span.status.status_code.name,
    }


def make_provider(service: str, exporters: Sequence[SpanExporter]) -> TracerProvider:
    provider = TracerProvider(resource=Resource.create({"service.name": service}))
    for exporter in exporters:
        provider.add_span_processor(BatchSpanProcessor(exporter, schedule_delay_millis=1000))
    return provider


def configure(service: str, csv_dir: str | None) -> trace.Tracer:
    """Build this process's tracer. A collector is used only if its endpoint is set."""
    exporters: list[SpanExporter] = []
    if csv_dir:
        exporters.append(CsvSpanExporter(Path(csv_dir), service))
    if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        exporters.append(OTLPSpanExporter())
    return make_provider(service, exporters).get_tracer("voxserve")


class ReplicaMeter:
    """Records the work of one model replica."""

    def __init__(self, tracer: trace.Tracer, backend: str, model_id: str, replica_id: str) -> None:
        self._tracer = tracer
        self._base = ServedBy(backend, model_id, replica_id)
        self._active = 0

    def by(self, batch_size: int = 1) -> ServedBy:
        base = self._base
        return ServedBy(
            base.backend, base.model_id, base.replica_id, batch_size, max(1, self._active)
        )

    @contextmanager
    def work(self, name: str, carrier: Carrier) -> Iterator[Span]:
        """Trace one request. The span ends when the model is idle again.

        Without a carrier the work belongs to no turn yet, as with partial
        transcripts. It counts towards concurrency but leaves no span.
        """
        self._active += 1
        span: Span = trace.INVALID_SPAN
        if carrier:
            parent = TraceContextTextMapPropagator().extract(dict(carrier))
            span = self._tracer.start_span(name, context=parent, attributes=asdict(self.by()))
        finished = False
        try:
            yield span
            finished = True
        except Exception as exc:
            finished = True
            span.set_status(Status(StatusCode.ERROR, repr(exc)))
            raise
        finally:
            # Neither finished nor failed means cancelled: CancelledError and
            # GeneratorExit are not `Exception`s.
            span.set_attribute("cancelled", not finished)
            span.end()
            self._active -= 1


class TurnTrace:
    """The trace of one turn. Stages are measured with the wall clock, because
    spans from other processes have to line up with them."""

    def __init__(self, tracer: trace.Tracer, local: ServedBy, turn: int, silence_ms: float) -> None:
        self.detected_ns = time.time_ns()
        self._tracer = tracer
        self._local = local
        self._turn = turn
        self._open = True
        speech_ended_ns = self.detected_ns - int(silence_ms * 1e6)
        self._span = tracer.start_span(
            "turn", start_time=speech_ended_ns, attributes={**asdict(local), "turn": turn}
        )
        self._context = trace.set_span_in_context(self._span)
        self.carrier: dict[str, str] = {}
        TraceContextTextMapPropagator().inject(self.carrier, self._context)
        self._speech_ended_ns = speech_ended_ns

    def speech_end(self, by: ServedBy) -> None:
        """The wait from the caller falling silent until we were sure of it."""
        self.stage("vad.speech_end", by, since_ns=self._speech_ended_ns)

    def stage(
        self,
        name: str,
        by: ServedBy | None = None,
        since_ns: int | None = None,
        until_ns: int | None = None,
    ) -> float:
        """Record a stage, which ends now by default. Returns its length in milliseconds."""
        start, end = since_ns or self.detected_ns, until_ns or time.time_ns()
        if self._open:
            attributes = {**asdict(by or self._local), "turn": self._turn}
            self._tracer.start_span(
                name, context=self._context, start_time=start, attributes=attributes
            ).end(end)
        return (end - start) / 1e6

    def set(self, key: str, value: str | bool | int) -> None:
        self._span.set_attribute(key, value)

    def finish(self, outcome: str) -> None:
        """Close the turn. Only the first outcome counts."""
        if self._open:
            self._open = False
            self._span.set_attribute("outcome", outcome)
            if outcome == "error":
                self._span.set_status(Status(StatusCode.ERROR))
            self._span.end()
