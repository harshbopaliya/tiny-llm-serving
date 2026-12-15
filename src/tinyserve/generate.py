"""Autoregressive decoding: with and without the KV cache, plus sampling.

`decode_naive`  re-runs the model over the whole sequence for every new token -> O(n^2).
`decode_cached` runs one prefill over the prompt, then one token per step     -> O(n).
Both yield identical tokens under greedy decoding (asserted in tests).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import torch

from .model import GPT


@dataclass
class SamplingParams:
    max_new_tokens: int = 64
    temperature: float = 0.0  # 0 = greedy
    top_k: int = 0  # 0 = disabled
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    seed: int | None = None
    stop: list[str] = field(default_factory=list)


def apply_repetition_penalty(logits: torch.Tensor, seen: list[int], penalty: float) -> torch.Tensor:
    if penalty == 1.0 or not seen:
        return logits
    idx = torch.tensor(sorted(set(seen)), dtype=torch.long)
    vals = logits[idx]
    logits[idx] = torch.where(vals > 0, vals / penalty, vals * penalty)
    return logits


def sample_next(
    logits: torch.Tensor, params: SamplingParams, seen: list[int], rng: torch.Generator | None
) -> int:
    """logits: [vocab] for the last position."""
    logits = apply_repetition_penalty(logits.float().clone(), seen, params.repetition_penalty)
    if params.temperature <= 0:
        return int(torch.argmax(logits))
    logits = logits / params.temperature
    if params.top_k > 0:
        kth = torch.topk(logits, min(params.top_k, logits.numel())).values[-1]
        logits[logits < kth] = float("-inf")
    probs = torch.softmax(logits, dim=-1)
    if params.top_p < 1.0:
        sorted_p, order = torch.sort(probs, descending=True)
        keep = torch.cumsum(sorted_p, dim=-1) - sorted_p < params.top_p  # always keeps the top token
        sorted_p[~keep] = 0.0
        probs = torch.zeros_like(probs).scatter(0, order, sorted_p)
        probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1, generator=rng))


def _rng(seed: int | None) -> torch.Generator | None:
    if seed is None:
        return None
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def decode_cached(
    model: GPT,
    prompt_ids: list[int],
    params: SamplingParams,
    should_stop: Callable[[], bool] = lambda: False,
) -> Iterator[int]:
    rng = _rng(params.seed)
    seen = list(prompt_ids)
    cache = model.new_cache(len(prompt_ids) + params.max_new_tokens)
    logits = model(torch.tensor([prompt_ids]), cache)[0, -1]  # prefill: whole prompt at once
    for _ in range(params.max_new_tokens):
        if should_stop():
            return
        tok = sample_next(logits, params, seen, rng)
        yield tok
        if tok == model.cfg.eos_token_id:
            return
        seen.append(tok)
        if len(seen) >= cache.max_seq:  # token budget or context window reached: skip the extra forward
            return
        logits = model(torch.tensor([[tok]]), cache)[0, -1]  # decode: one new token


def decode_naive(
    model: GPT,
    prompt_ids: list[int],
    params: SamplingParams,
    should_stop: Callable[[], bool] = lambda: False,
) -> Iterator[int]:
    rng = _rng(params.seed)
    ids = list(prompt_ids)
    for _ in range(params.max_new_tokens):
        if should_stop() or len(ids) >= model.cfg.n_positions:
            return
        logits = model(torch.tensor([ids]))[0, -1]  # recompute the full sequence every step
        tok = sample_next(logits, params, ids, rng)
        yield tok
        if tok == model.cfg.eos_token_id:
            return
        ids.append(tok)
