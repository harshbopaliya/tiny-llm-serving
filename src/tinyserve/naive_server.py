"""Phase 1 baseline: how NOT to serve a model.

- loads the weights and tokenizer on every request (seconds of latency, memory spikes)
- decodes without a KV cache (O(n^2) per completion)
- no streaming: the client sees nothing until the whole completion is done
- no admission control: every concurrent request loads its own copy of the model

Run it next to the real server and point `bench/load_test.py` at both to see the difference.
"""

from __future__ import annotations

import os
import time

from fastapi import FastAPI
from pydantic import BaseModel

from .generate import SamplingParams, decode_naive
from .model import load_pretrained, tiny_random_model
from .tokenizer import ByteTokenizer, HFTokenizer

MODEL = os.environ.get("SERVE_MODEL_NAME", "distilgpt2")
app = FastAPI(title="Naive LLM server (baseline)")


class Req(BaseModel):
    prompt: str
    max_new_tokens: int = 64


@app.post("/v1/generate")
def generate(req: Req) -> dict:
    t0 = time.perf_counter()
    if MODEL == "tiny-random":
        model, tok = tiny_random_model(), ByteTokenizer()
    else:
        model, tok = load_pretrained(MODEL), HFTokenizer(MODEL)  # every. single. request.
    load_ms = (time.perf_counter() - t0) * 1000
    ids = tok.encode(req.prompt)
    out = list(decode_naive(model, ids, SamplingParams(max_new_tokens=req.max_new_tokens, repetition_penalty=1.2)))
    text = tok.decode([t for t in out if t != tok.eos_token_id])
    return {
        "text": text,
        "usage": {"prompt_tokens": len(ids), "completion_tokens": len(out)},
        "timings": {"load_ms": round(load_ms, 1), "total_ms": round((time.perf_counter() - t0) * 1000, 1)},
    }
