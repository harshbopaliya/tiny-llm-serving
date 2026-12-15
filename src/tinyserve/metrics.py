"""Prometheus metrics for the serving layer (exposed at GET /metrics)."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

_LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60)
_TOKEN_BUCKETS = (0.005, 0.01, 0.02, 0.04, 0.08, 0.15, 0.3, 0.6, 1.2)


class Metrics:
    def __init__(self) -> None:
        r = self.registry = CollectorRegistry()
        self.requests = Counter("llm_requests", "Requests by endpoint and status", ["endpoint", "status"], registry=r)
        self.rejected = Counter("llm_rejected", "Requests rejected by admission control", ["reason"], registry=r)
        self.finish = Counter("llm_finish", "Completed generations by finish reason", ["reason"], registry=r)
        self.prompt_tokens = Counter("llm_prompt_tokens", "Prompt tokens processed", registry=r)
        self.generated_tokens = Counter("llm_generated_tokens", "Tokens generated", registry=r)

        self.queue_wait = Histogram("llm_queue_wait_seconds", "Time waiting for a slot", buckets=_LATENCY_BUCKETS, registry=r)
        self.ttft = Histogram("llm_time_to_first_token_seconds", "Arrival to first token", buckets=_LATENCY_BUCKETS, registry=r)
        self.tpot = Histogram("llm_time_per_output_token_seconds", "Inter-token latency", buckets=_TOKEN_BUCKETS, registry=r)
        self.e2e = Histogram("llm_request_duration_seconds", "Arrival to last token", buckets=_LATENCY_BUCKETS, registry=r)

        self.inflight = Gauge("llm_inflight_requests", "Generations currently running", registry=r)
        self.queue_depth = Gauge("llm_queue_depth", "Requests waiting for a slot", registry=r)
        self.kv_cache_bytes = Gauge("llm_kv_cache_bytes", "KV-cache memory currently allocated", registry=r)
        self.model_load_seconds = Gauge("llm_model_load_seconds", "Model load time at start-up", registry=r)
        self.model_parameters = Gauge("llm_model_parameters", "Model parameter count", registry=r)

    def render(self) -> bytes:
        return generate_latest(self.registry)
