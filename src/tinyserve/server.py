"""Production serving API (phases 2-4): load once, SSE streaming, KV cache, budgets, metrics."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .config import Settings
from .engine import AdmissionError, Engine
from .generate import SamplingParams
from .metrics import Metrics

log = logging.getLogger("tinyserve")


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=20_000)
    max_new_tokens: int | None = Field(None, ge=1, le=4096)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    top_k: int = Field(0, ge=0, le=1000)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    repetition_penalty: float = Field(1.2, ge=1.0, le=2.0)
    seed: int | None = None
    stop: list[str] = Field(default_factory=list, max_length=4)
    use_kv_cache: bool = True  # set false to compare against O(n^2) decoding

    def sampling(self, default_max: int) -> SamplingParams:
        return SamplingParams(
            max_new_tokens=self.max_new_tokens or default_max,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            repetition_penalty=self.repetition_penalty,
            seed=self.seed,
            stop=[s for s in self.stop if s],
        )


def _error(exc: AdmissionError) -> JSONResponse:
    headers = {"Retry-After": str(max(1, round(exc.retry_after)))} if exc.retry_after else {}
    return JSONResponse({"error": exc.reason, "detail": str(exc)}, status_code=exc.status_code, headers=headers)


def create_app(settings: Settings | None = None, engine_factory: Callable[[Settings, Metrics], Engine] | None = None) -> FastAPI:
    settings = settings or Settings()
    metrics = Metrics()
    factory = engine_factory or Engine.load

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load once, at start-up, off the event loop. /readyz stays 503 until this finishes.
        app.state.engine = await run_in_threadpool(factory, settings, metrics)
        log.info("model loaded: %s", app.state.engine.info())
        yield
        app.state.engine.shutdown()

    app = FastAPI(title="Tiny-LLM Inference Server", version="0.1.0", lifespan=lifespan)
    app.state.engine = None

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = rid
        if request.url.path.startswith("/v1/"):
            metrics.requests.labels(request.url.path, str(response.status_code)).inc()
        log.info(json.dumps({"rid": rid, "method": request.method, "path": request.url.path,
                             "status": response.status_code, "ms": round((time.perf_counter() - t0) * 1000, 1)}))
        return response

    def engine() -> Engine:
        return app.state.engine

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> JSONResponse:
        ready = app.state.engine is not None
        return JSONResponse({"ready": ready}, status_code=200 if ready else 503)

    @app.get("/v1/model")
    def model_info() -> dict:
        return {**engine().info(), **engine().load_state}

    @app.post("/v1/generate")
    async def generate(req: GenerateRequest):
        try:
            return await engine().generate(req.prompt, req.sampling(settings.default_max_new_tokens), req.use_kv_cache)
        except AdmissionError as exc:
            return _error(exc)

    @app.post("/v1/generate/stream")
    async def generate_stream(req: GenerateRequest):
        events = engine().stream(req.prompt, req.sampling(settings.default_max_new_tokens), req.use_kv_cache)
        try:
            first = await anext(events)  # runs budget checks + admission: errors get real status codes
        except AdmissionError as exc:
            return _error(exc)

        async def sse():
            yield f"event: start\ndata: {json.dumps(first)}\n\n"
            async for ev in events:
                yield f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/metrics")
    def prometheus() -> Response:
        return Response(metrics.render(), media_type="text/plain; version=0.0.4")

    return app


def build_app() -> FastAPI:  # uvicorn --factory tinyserve.server:build_app
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return create_app()
