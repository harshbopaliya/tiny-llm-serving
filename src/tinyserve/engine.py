"""The inference engine: load once, admission control, budgets, streaming, cancellation.

Decoding is CPU-bound, so it runs in a small dedicated thread pool (one thread per
concurrency slot). Tokens are handed back to the event loop through an asyncio.Queue, so
the HTTP layer can stream them while other requests are accepted.

Request lifecycle:
  validate budgets (413) -> admit: slot free? queue full? (429) -> wait for slot (503 on
  timeout) -> prefill + decode in a worker thread -> stream deltas, honour stop strings,
  deadline and client disconnect -> release the slot when the worker has really stopped.
"""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import torch

from .config import Settings
from .generate import SamplingParams, decode_cached, decode_naive
from .kvcache import KVCache
from .metrics import Metrics
from .model import GPT, load_pretrained, tiny_random_model
from .tokenizer import ByteTokenizer, HFTokenizer, StreamDecoder, Tokenizer


class AdmissionError(Exception):
    status_code = 503
    reason = "unavailable"

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class Overloaded(AdmissionError):
    status_code, reason = 429, "queue_full"


class QueueTimeout(AdmissionError):
    status_code, reason = 503, "queue_timeout"


class PromptTooLong(AdmissionError):
    status_code, reason = 413, "prompt_too_long"


def _held_back(text: str, stops: list[str]) -> int:
    """Length of the longest suffix of `text` that is a proper prefix of a stop string."""
    best = 0
    for s in stops:
        for n in range(min(len(s) - 1, len(text)), best, -1):
            if text.endswith(s[:n]):
                best = n
                break
    return best


class Engine:
    def __init__(self, model: GPT, tokenizer: Tokenizer, settings: Settings, metrics: Metrics | None = None):
        self.model, self.tokenizer, self.settings = model, tokenizer, settings
        self.metrics = metrics or Metrics()
        self._slots = asyncio.Semaphore(settings.max_concurrency)
        self._waiting = 0
        self._inflight = 0
        self._executor = ThreadPoolExecutor(settings.max_concurrency, thread_name_prefix="decode")
        self.metrics.model_parameters.set(model.num_parameters)

    @classmethod
    def load(cls, settings: Settings, metrics: Metrics | None = None) -> Engine:
        """Load weights and tokenizer exactly once per process."""
        metrics = metrics or Metrics()
        if settings.torch_threads > 0:
            torch.set_num_threads(settings.torch_threads)
        t0 = time.perf_counter()
        if settings.model_name == "tiny-random":
            model, tok = tiny_random_model(), ByteTokenizer()
        else:
            model, tok = load_pretrained(settings.model_name), HFTokenizer(settings.model_name)
        # warm-up: first forward pays one-off allocation/kernel-selection costs
        list(decode_cached(model, tok.encode("Hello"), SamplingParams(max_new_tokens=2)))
        metrics.model_load_seconds.set(time.perf_counter() - t0)
        return cls(model, tok, settings, metrics)

    # ---- info -----------------------------------------------------------------------
    def info(self) -> dict:
        c = self.model.cfg
        return {
            "model": self.settings.model_name,
            "parameters": self.model.num_parameters,
            "n_layer": c.n_layer,
            "n_head": c.n_head,
            "n_embd": c.n_embd,
            "context_window": c.n_positions,
            "kv_cache_bytes_per_token": KVCache.bytes_per_token(c.n_layer, c.n_head, c.head_dim),
            "max_concurrency": self.settings.max_concurrency,
            "max_queue": self.settings.max_queue,
        }

    @property
    def load_state(self) -> dict:
        return {"inflight": self._inflight, "waiting": self._waiting}

    # ---- budgets ----------------------------------------------------------------------
    def _prepare(self, prompt: str, params: SamplingParams) -> tuple[list[int], SamplingParams]:
        s, ctx = self.settings, self.model.cfg.n_positions
        ids = self.tokenizer.encode(prompt)
        if not ids:
            raise PromptTooLong("prompt is empty after tokenisation")
        if len(ids) > min(s.max_prompt_tokens, ctx - 1):
            self.metrics.rejected.labels("prompt_too_long").inc()
            raise PromptTooLong(f"prompt has {len(ids)} tokens; limit is {min(s.max_prompt_tokens, ctx - 1)}")
        # clamp output to the server cap and to what still fits in the context window
        max_new = min(params.max_new_tokens, s.max_new_tokens_cap, ctx - len(ids))
        return ids, replace(params, max_new_tokens=max_new)

    # ---- admission control ------------------------------------------------------------
    async def _admit(self) -> float:
        s = self.settings
        if self._slots.locked() and self._waiting >= s.max_queue:
            self.metrics.rejected.labels("queue_full").inc()
            raise Overloaded("server is at capacity", retry_after=1.0)
        self._waiting += 1
        self.metrics.queue_depth.set(self._waiting)
        t0 = time.perf_counter()
        try:
            await asyncio.wait_for(self._slots.acquire(), timeout=s.queue_timeout_s)
        except TimeoutError:
            self.metrics.rejected.labels("queue_timeout").inc()
            raise QueueTimeout("timed out waiting for a free slot", retry_after=2.0) from None
        finally:
            self._waiting -= 1
            self.metrics.queue_depth.set(self._waiting)
        waited = time.perf_counter() - t0
        self.metrics.queue_wait.observe(waited)
        return waited

    def _release(self, kv_bytes: int) -> None:
        self._inflight -= 1
        self.metrics.inflight.set(self._inflight)
        self.metrics.kv_cache_bytes.dec(kv_bytes)
        self._slots.release()

    # ---- generation -------------------------------------------------------------------
    async def stream(
        self, prompt: str, params: SamplingParams, use_kv_cache: bool = True
    ) -> AsyncIterator[dict]:
        """Yield `start`, then `token`…, then `done`. Admission errors raise before `start`."""
        arrived = time.perf_counter()
        request_id = uuid.uuid4().hex[:12]
        ids, params = self._prepare(prompt, params)
        queue_s = await self._admit()

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        cancel = threading.Event()
        started = time.perf_counter()
        deadline = started + self.settings.request_timeout_s
        timed_out = threading.Event()

        def should_stop() -> bool:
            if time.perf_counter() > deadline:
                timed_out.set()
                return True
            return cancel.is_set()

        decode = decode_cached if use_kv_cache else decode_naive
        c = self.model.cfg
        kv_bytes = (
            KVCache.bytes_per_token(c.n_layer, c.n_head, c.head_dim) * (len(ids) + params.max_new_tokens)
            if use_kv_cache else 0
        )

        def worker() -> None:
            try:
                for tok in decode(self.model, ids, params, should_stop):
                    loop.call_soon_threadsafe(queue.put_nowait, ("tok", tok))
                loop.call_soon_threadsafe(queue.put_nowait, ("end", None))
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, ("err", exc))

        self._inflight += 1
        self.metrics.inflight.set(self._inflight)
        self.metrics.kv_cache_bytes.inc(kv_bytes)
        self.metrics.prompt_tokens.inc(len(ids))
        future = loop.run_in_executor(self._executor, worker)
        # the slot is freed only once the worker thread has actually stopped
        future.add_done_callback(lambda _: self._release(kv_bytes))

        decoder = StreamDecoder(self.tokenizer)
        sent = 0
        n_tokens = 0
        first_at = last_at = None
        finish: str | None = None
        try:
            yield {"type": "start", "id": request_id, "prompt_tokens": len(ids),
                   "max_new_tokens": params.max_new_tokens, "queue_ms": round(queue_s * 1000, 1)}
            while True:
                kind, val = await queue.get()
                if kind == "err":
                    raise val
                if kind == "end":
                    break
                now = time.perf_counter()
                if first_at is None:
                    first_at = now
                    self.metrics.ttft.observe(now - arrived)
                else:
                    self.metrics.tpot.observe(now - last_at)
                last_at = now
                n_tokens += 1
                if val == self.tokenizer.eos_token_id:
                    finish = "stop"
                    break
                decoder.push(val)
                text = decoder.text
                hit = min((text.find(s) for s in params.stop if s in text), default=-1)
                if hit >= 0:
                    if hit > sent:
                        yield {"type": "token", "text": text[sent:hit]}
                    sent = hit
                    finish = "stop"
                    cancel.set()
                    break
                safe = len(text) - _held_back(text, params.stop)
                if safe > sent:
                    yield {"type": "token", "text": text[sent:safe]}
                    sent = safe
            if finish is None:
                text = decoder.text
                if len(text) > sent:
                    yield {"type": "token", "text": text[sent:]}
                    sent = len(text)
                finish = "timeout" if timed_out.is_set() else "length"

            total = time.perf_counter() - arrived
            self.metrics.e2e.observe(total)
            self.metrics.finish.labels(finish).inc()
            self.metrics.generated_tokens.inc(n_tokens)
            decode_s = (last_at - first_at) if first_at and last_at and n_tokens > 1 else 0.0
            yield {
                "type": "done",
                "id": request_id,
                "finish_reason": finish,
                "usage": {"prompt_tokens": len(ids), "completion_tokens": n_tokens,
                          "total_tokens": len(ids) + n_tokens},
                "timings": {
                    "queue_ms": round(queue_s * 1000, 1),
                    "ttft_ms": round(((first_at or time.perf_counter()) - arrived) * 1000, 1),
                    "total_ms": round(total * 1000, 1),
                    "decode_tokens_per_s": round((n_tokens - 1) / decode_s, 1) if decode_s else None,
                    "kv_cache": use_kv_cache,
                },
            }
        finally:
            cancel.set()  # client disconnect / stop string / error: stop the worker promptly

    async def generate(self, prompt: str, params: SamplingParams, use_kv_cache: bool = True) -> dict:
        parts: list[str] = []
        done: dict = {}
        async for ev in self.stream(prompt, params, use_kv_cache):
            if ev["type"] == "token":
                parts.append(ev["text"])
            elif ev["type"] == "done":
                done = ev
        return {"text": "".join(parts), **{k: v for k, v in done.items() if k != "type"}}

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
