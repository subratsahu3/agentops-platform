"""OpenTelemetry integration: distributed trace spans, token consumption, and cost telemetry."""

from __future__ import annotations

import contextlib
import logging
import time
from typing import Any, Dict, Generator, List, Optional
from pydantic import BaseModel, Field

logger = logging.getLogger("agentops.telemetry")


class SpanRecord(BaseModel):
    span_id: str
    trace_id: str
    name: str
    node_id: Optional[str] = None
    start_time_epoch: float
    duration_ms: float
    attributes: Dict[str, Any] = Field(default_factory=dict)
    events: List[Dict[str, Any]] = Field(default_factory=list)


class InMemoryTraceCollector:
    """Collects and stores execution traces in memory for real-time visualization and inspection."""

    def __init__(self, max_records: int = 1000):
        self.max_records = max_records
        self.spans: List[SpanRecord] = []

    def record_span(self, span: SpanRecord) -> None:
        self.spans.append(span)
        if len(self.spans) > self.max_records:
            self.spans.pop(0)

    def get_traces_by_workflow(self, workflow_id: str) -> List[SpanRecord]:
        return [
            s for s in self.spans
            if s.attributes.get("workflow_id") == workflow_id
        ]

    def get_aggregate_metrics(self) -> Dict[str, Any]:
        total_tokens = sum(s.attributes.get("total_tokens", 0) for s in self.spans)
        total_cost_usd = sum(s.attributes.get("cost_usd", 0.0) for s in self.spans)
        avg_duration = (
            sum(s.duration_ms for s in self.spans) / len(self.spans)
            if self.spans else 0.0
        )
        return {
            "total_spans": len(self.spans),
            "total_tokens_consumed": total_tokens,
            "total_cost_usd": round(total_cost_usd, 6),
            "avg_span_latency_ms": round(avg_duration, 2),
        }


# Global in-memory collector
trace_collector = InMemoryTraceCollector()


@contextlib.contextmanager
def trace_step(
    name: str,
    workflow_id: str,
    node_id: Optional[str] = None,
    attributes: Optional[Dict[str, Any]] = None
) -> Generator[Dict[str, Any], None, None]:
    """Context manager for tracing workflow steps with high-resolution timestamps."""
    import uuid

    span_id = str(uuid.uuid4())[:8]
    trace_id = workflow_id[:8]
    start_time = time.perf_counter()
    epoch_start = time.time()
    span_attrs = attributes.copy() if attributes else {}
    span_attrs.update({"workflow_id": workflow_id})
    if node_id:
        span_attrs["node_id"] = node_id

    try:
        yield span_attrs
    finally:
        duration_ms = (time.perf_counter() - start_time) * 1000.0
        record = SpanRecord(
            span_id=span_id,
            trace_id=trace_id,
            name=name,
            node_id=node_id,
            start_time_epoch=epoch_start,
            duration_ms=round(duration_ms, 2),
            attributes=span_attrs,
        )
        trace_collector.record_span(record)
