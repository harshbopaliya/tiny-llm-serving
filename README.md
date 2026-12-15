# Tiny-LLM Inference & Serving Platform

A serving layer around a tiny CPU language model, written as a production-style HTTP service:
a naive server that falls over → **load once + token streaming** → a **hand-written KV cache**
(O(n²) → O(n) decoding) → **budgets, admission control and Prometheus metrics**.

The GPT-2 forward pass, attention with the KV cache, sampling and the serving engine are all
written from scratch in PyTorch. Real `distilgpt2` weights are loaded into it, and a test checks
its logits against the Hugging Face reference.

## Overview

Serving a language model over HTTP is more than calling `generate()`. Each request needs a memory
budget, a limit on how many generations run at once, a deadline, a way to stop early when a client
disconnects, and metrics that show what is happening. This project builds those pieces in steps, and
measures each step against the naive version it replaces.

## Features

- GPT-2 architecture implemented from scratch (`model.py`), with `distilgpt2` weights loaded into it
- A preallocated KV cache, with decoding that matches the uncached path token for token
- Greedy and sampled decoding: temperature, top-k, top-p, repetition penalty and seeds
- Weights loaded once at start-up, with `/readyz` returning 503 until the model is ready and warm
- Server-Sent Events token streaming, and a JSON endpoint for non-streaming clients
- Incremental UTF-8 decoding, so a stream never emits half a character
- Stop strings with hold-back, so a partial stop string is never sent to the client
- Budgets: prompt-token limit (413), output-token cap, context-window clamp, and a wall-clock deadline
  (`finish_reason: timeout`)
- Admission control: a concurrency limit, a bounded wait queue, and 429/503 responses with `Retry-After`
- Cancellation when a client disconnects or a stop string is reached
- Prometheus metrics at `/metrics` for TTFT, time per output token, queue wait, end-to-end latency,
  in-flight requests, queue depth and KV-cache bytes
- Settings from `SERVE_*` environment variables
- A Dockerfile that bakes the weights into the image, and a Compose file that adds Prometheus

## How it works

```mermaid
flowchart LR
    C[client] -->|POST /v1/generate/stream| A{admission}
    A -- prompt > budget --> E413[413]
    A -- slots busy & queue full --> E429[429 + Retry-After]
    A -- waited too long --> E503[503]
    A -->|slot acquired| W[decode thread pool<br/>one thread per slot]
    W --> P[prefill prompt<br/>fills KV cache]
    P --> D[decode 1 token/step<br/>reads + appends KV cache]
    D -->|tokens via asyncio.Queue| S[SSE: start → token… → done]
    S --> C
    D -. stop string / deadline / disconnect .-> X[cancel + free slot]
    M[(/metrics<br/>TTFT · TPOT · queue · inflight · KV bytes)] --- A & W & S
```

## The four phases

| Phase | What changes | Where |
|---|---|---|
| **1. Naive baseline** | Loads the weights on *every* request, decodes without a cache, no streaming, no limits. Under concurrent load each request loads its own model copy: latency is many seconds and memory spikes. | `naive_server.py` |
| **2. Load once & stream** | Weights load once at start-up (`/readyz` is 503 until ready, then a warm-up pass). Tokens stream as Server-Sent Events. The incremental decoder never emits half a UTF-8 character. | `engine.py`, `server.py`, `tokenizer.py` |
| **3. KV cache** | One preallocated `[layers, batch, heads, max_seq, head_dim]` tensor per K and V. Prefill writes the whole prompt; each decode step computes Q/K/V for **one** token and attends over the cache. Cached and uncached decoding produce identical tokens (tested). | `kvcache.py`, `model.py`, `generate.py` |
| **4. Budgets & metrics** | Prompt-token budget (413), output tokens clamped to a cap and the context window, wall-clock deadline (`finish_reason: timeout`), a concurrency semaphore plus bounded queue (429/503 with `Retry-After`), cancellation on client disconnect or stop string, and Prometheus histograms for TTFT, time-per-output-token, queue wait and end-to-end latency. | `engine.py`, `metrics.py` |

## Benchmarks

All numbers are from a laptop CPU, distilgpt2 (81.9M params), using the scripts in `bench/`.

**Phase 3: KV cache** (`bench/bench_kvcache.py`, greedy, 6-token prompt)

| New tokens | No cache: total | No cache: ms/token (last 10) | **KV cache: total** | **KV cache: ms/token** | Speed-up | Same tokens? |
|---|---|---|---|---|---|---|
| 32 | 1.20 s | 42.7 | 0.72 s | 20.9 | 1.7× | ✓ |
| 64 | 3.35 s | 74.5 | 1.48 s | 35.2 | 2.3× | ✓ |
| 128 | 10.86 s | 156.6 | 3.14 s | 25.6 | 3.5× | ✓ |
| 256 | 39.56 s | 256.4 | 6.24 s | 20.5 | **6.3×** | ✓ |

Without the cache, per-token latency grows linearly with length, so total time is quadratic.
With the cache it stays flat. Outputs are token-for-token identical.

**Phases 1 → 2/4: naive server vs this server** (`bench/load_test.py`, 48 new tokens)

| Scenario | Naive server | **This server** |
|---|---|---|
| Sequential requests: p50 latency | 5.1 s | **1.1 s** |
| Sequential: time to first token (p50) | 5.1 s (no streaming) | **36 ms** |
| Sequential throughput | 7.1 tok/s | **41.8 tok/s** |
| Model load per request | ~2.9 s, every request | 0 (loaded once at start-up) |
| 16 concurrent clients | – (each would load its own model copy) | 10 served, **6 shed with 429** in milliseconds; aggregate 56 tok/s |

With `MAX_CONCURRENCY=2` and `MAX_QUEUE=8`, exactly 2 + 8 = 10 requests were admitted and the rest
were rejected immediately with `Retry-After`, instead of every client waiting longer and longer.
The Prometheus counters after both runs (6 sequential + 10 admitted concurrent = 16 OK):

```text
llm_requests_total{endpoint="/v1/generate/stream",status="200"} 16.0
llm_requests_total{endpoint="/v1/generate/stream",status="429"} 6.0
llm_rejected_total{reason="queue_full"} 6.0
llm_generated_tokens_total 768.0
llm_model_load_seconds 8.58
```

## Project structure

```
src/tinyserve/
  config.py        Settings (SERVE_* environment variables)
  model.py         GPT, attention, MLP, load_pretrained (distilgpt2), tiny_random_model
  kvcache.py       preallocated K/V cache
  generate.py      sampling (temperature, top-k, top-p, repetition penalty), cached and naive decoding
  tokenizer.py     Hugging Face tokenizer, byte tokenizer, incremental UTF-8 StreamDecoder
  engine.py        Engine: budgets, admission control, worker threads, stop strings, cancellation
  server.py        FastAPI app: /v1/generate, /v1/generate/stream, /v1/model, /healthz, /readyz, /metrics
  metrics.py       Prometheus metrics
  naive_server.py  phase-1 baseline server
bench/
  bench_kvcache.py O(n²) vs O(n) decoding
  load_test.py     sequential and concurrent load against either server
tests/             KV-cache equivalence, sampling, server behaviour, slow GPT-2 reference test
ops/prometheus.yml Prometheus scrape config for the Compose stack
Dockerfile         CPU PyTorch image with the weights baked in
docker-compose.yml the server plus Prometheus
```

## Getting started

Requirements: Python 3.11 or newer. The CPU build of PyTorch is installed separately from the default
index, which keeps the install small.

```bash
python -m venv .venv && source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

uvicorn --factory tinyserve.server:build_app --port 8000         # the real server
uvicorn tinyserve.naive_server:app --port 8001                    # phase-1 baseline

curl -N localhost:8000/v1/generate/stream -H 'content-type: application/json' \
     -d '{"prompt": "Once upon a time", "max_new_tokens": 40, "temperature": 0.8, "top_p": 0.95, "seed": 1}'

python bench/bench_kvcache.py                                     # O(n^2) vs O(n)
python bench/load_test.py --scenario concurrent --clients 16      # admission control under load
python bench/load_test.py --url http://127.0.0.1:8001 --scenario concurrent --clients 4 --naive
```

With Docker, `docker compose up --build` starts the server on port 8000 and Prometheus on port 9090,
which scrapes `/metrics` every 5 seconds.

## Configuration

Settings are read from `SERVE_*` environment variables (or a `.env` file). The defaults are in
`src/tinyserve/config.py`:

| Variable | Purpose |
|---|---|
| `SERVE_MODEL_NAME` | `distilgpt2`, `gpt2`, or `tiny-random` for tests |
| `SERVE_MAX_CONCURRENCY` | generations running at once |
| `SERVE_MAX_QUEUE` | requests allowed to wait for a slot; beyond this, 429 |
| `SERVE_QUEUE_TIMEOUT_S` | maximum wait for a slot; beyond this, 503 |
| `SERVE_MAX_PROMPT_TOKENS` | longer prompts are rejected with 413 |
| `SERVE_MAX_NEW_TOKENS_CAP` | requested `max_new_tokens` is clamped to this |
| `SERVE_DEFAULT_MAX_NEW_TOKENS` | used when a request does not set `max_new_tokens` |
| `SERVE_REQUEST_TIMEOUT_S` | wall-clock budget; generation stops with `finish_reason: timeout` |
| `SERVE_TORCH_THREADS` | torch thread count (`0` lets torch decide) |

## API

| Method | Path | Notes |
|---|---|---|
| `POST` | `/v1/generate` | JSON: `text`, `finish_reason` (`stop`/`length`/`timeout`), `usage`, `timings` (queue, TTFT, total, tokens/s) |
| `POST` | `/v1/generate/stream` | SSE events `start` → `token`… → `done` |
| `GET` | `/v1/model` | parameters, layers, context window, KV bytes per token, current load |
| `GET` | `/healthz`, `/readyz` | liveness / readiness (model loaded) |
| `GET` | `/metrics` | Prometheus |

Request body: `prompt`, `max_new_tokens`, `temperature` (0 = greedy), `top_k`, `top_p`,
`repetition_penalty`, `seed`, `stop` (up to 4 strings), `use_kv_cache` (set `false` to compare).

## Testing

```bash
pytest            # tiny random model: KV-cache equivalence, sampling, SSE, 413/429/503, timeouts, metrics
pytest -m slow    # from-scratch GPT-2 vs Hugging Face logits on real distilgpt2 weights
```

The default run uses a tiny random model and needs no downloads. The `slow` test downloads
`distilgpt2`. CI runs `ruff check`, the default test suite, and a short KV-cache benchmark with
`--model tiny-random`.

## Design notes

- **Why a semaphore + bounded queue instead of "accept everything"?** CPU decoding doesn't speed up
  with more parallel requests; it just spreads the same compute thinner, and everyone's latency grows.
  Capping in-flight work keeps per-request latency predictable. Shedding load early with 429 lets
  clients and load balancers back off.
- **Why release the slot from the worker's done-callback?** A disconnected client cancels the HTTP
  task immediately, but the decode thread only notices at its next step. Releasing when the thread
  has actually stopped keeps the concurrency limit honest.
- **Why stop-string hold-back?** If the stop string is `"\n\n"` and a token ends in `"\n"`, emitting
  it right away would leak half the stop string. The engine holds back any suffix that could still
  become a stop string.
- **Next steps:** continuous batching (iteration-level scheduling across requests), paged KV-cache
  blocks to cut fragmentation, int8 weight quantisation, and speculative decoding.

## License

MIT, as declared in `pyproject.toml`.
