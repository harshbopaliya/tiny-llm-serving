import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient

from tinyserve.config import Settings
from tinyserve.engine import Engine, Overloaded, QueueTimeout, _held_back
from tinyserve.generate import SamplingParams
from tinyserve.metrics import Metrics
from tinyserve.server import create_app


def make_settings(**kw) -> Settings:
    return Settings(model_name="tiny-random", **kw)


@pytest.fixture
def client():
    with TestClient(create_app(make_settings(max_prompt_tokens=64, max_new_tokens_cap=32))) as c:
        yield c


def sse_events(text: str) -> list[dict]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


def test_health_ready_and_model_info(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").status_code == 200
    info = client.get("/v1/model").json()
    assert info["n_layer"] == 2 and info["kv_cache_bytes_per_token"] == 2 * 2 * 4 * 16 * 4


def test_generate_json_with_budgets(client):
    r = client.post("/v1/generate", json={"prompt": "hello", "max_new_tokens": 500})
    body = r.json()
    assert r.status_code == 200
    assert body["usage"]["completion_tokens"] <= 32  # clamped to the server cap
    assert body["finish_reason"] in {"length", "stop"}
    assert "x-request-id" in r.headers


def test_cache_and_no_cache_give_same_text(client):
    a = client.post("/v1/generate", json={"prompt": "abc", "max_new_tokens": 16}).json()
    b = client.post("/v1/generate", json={"prompt": "abc", "max_new_tokens": 16, "use_kv_cache": False}).json()
    assert a["text"] == b["text"]


def test_prompt_too_long_is_413(client):
    r = client.post("/v1/generate", json={"prompt": "x" * 200})
    assert r.status_code == 413 and r.json()["error"] == "prompt_too_long"


def test_stream_event_order(client):
    r = client.post("/v1/generate/stream", json={"prompt": "hi", "max_new_tokens": 10})
    assert r.headers["content-type"].startswith("text/event-stream")
    events = sse_events(r.text)
    assert events[0]["type"] == "start" and events[-1]["type"] == "done"
    assert all(e["type"] == "token" for e in events[1:-1])
    assert events[-1]["timings"]["ttft_ms"] >= 0


def test_metrics_exposed(client):
    client.post("/v1/generate", json={"prompt": "hi", "max_new_tokens": 4})
    text = client.get("/metrics").text
    for name in ("llm_requests_total", "llm_generated_tokens_total", "llm_time_to_first_token_seconds_bucket",
                 "llm_inflight_requests", "llm_model_load_seconds"):
        assert name in text


def test_held_back_detects_partial_stop_prefix():
    assert _held_back("hello wor", ["world"]) == 3
    assert _held_back("hello", ["###"]) == 0


def test_stop_string_truncates_and_never_leaks(monkeypatch):
    def scripted(model, ids, params, should_stop=lambda: False):  # deterministic "model" output
        for b in b"Answer: 42\n\nUser: more":
            if should_stop():
                return
            yield b

    monkeypatch.setattr("tinyserve.engine.decode_cached", scripted)
    engine = Engine.load(make_settings())

    async def collect():
        return [ev async for ev in engine.stream("q", SamplingParams(max_new_tokens=64, stop=["\n\nUser:"]))]

    events = asyncio.run(collect())
    streamed = "".join(e["text"] for e in events if e["type"] == "token")
    assert streamed == "Answer: 42"  # no partial "\n" of the stop string was ever emitted
    assert events[-1]["finish_reason"] == "stop"


def test_admission_control_429_and_503():
    async def scenario():
        engine = Engine.load(make_settings(max_concurrency=1, max_queue=1, queue_timeout_s=0.2))
        fast_forward = engine.model.forward

        def slow_forward(*args, **kwargs):  # make each decode step take 10 ms
            time.sleep(0.01)
            return fast_forward(*args, **kwargs)

        engine.model.forward = slow_forward
        holder = engine.stream("hold", SamplingParams(max_new_tokens=200))
        await anext(holder)  # occupies the only slot
        waiter = asyncio.create_task(engine.generate("wait", SamplingParams(max_new_tokens=2)))
        await asyncio.sleep(0.05)  # waiter is now queued
        with pytest.raises(Overloaded):
            await engine.generate("rejected", SamplingParams(max_new_tokens=2))
        with pytest.raises(QueueTimeout):
            await waiter
        await holder.aclose()
        await asyncio.sleep(0.2)  # worker thread stops and frees the slot
        out = await engine.generate("after", SamplingParams(max_new_tokens=2))
        assert out["usage"]["completion_tokens"] >= 1
        text = Metrics.render(engine.metrics).decode()
        assert 'llm_rejected_total{reason="queue_full"} 1.0' in text
        assert 'llm_rejected_total{reason="queue_timeout"} 1.0' in text

    asyncio.run(scenario())


def test_timeout_budget():
    async def scenario():
        engine = Engine.load(make_settings(request_timeout_s=0.0))
        out = await engine.generate("x", SamplingParams(max_new_tokens=50))
        assert out["finish_reason"] == "timeout"

    asyncio.run(scenario())
