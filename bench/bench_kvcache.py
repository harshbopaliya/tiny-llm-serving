"""Phase 3 benchmark: per-token latency vs. sequence length, with and without the KV cache.

    python bench/bench_kvcache.py                      # distilgpt2
    python bench/bench_kvcache.py --model tiny-random  # no download

Without the cache, step n re-processes all n tokens, so per-token latency grows with
length (O(n^2) total). With the cache it stays roughly flat (O(n) total).
"""

from __future__ import annotations

import argparse
import statistics
import time
from itertools import pairwise

from tinyserve.generate import SamplingParams, decode_cached, decode_naive
from tinyserve.model import load_pretrained, tiny_random_model
from tinyserve.tokenizer import ByteTokenizer, HFTokenizer


def run(decode, model, ids, n) -> tuple[list[int], list[float]]:
    params = SamplingParams(max_new_tokens=n, temperature=0.0)
    toks, stamps = [], [time.perf_counter()]
    for t in decode(model, ids, params):
        toks.append(t)
        stamps.append(time.perf_counter())
    return toks, [b - a for a, b in pairwise(stamps)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilgpt2")
    ap.add_argument("--lengths", default="32,64,128,256")
    ap.add_argument("--prompt", default="The history of the city begins")
    args = ap.parse_args()

    if args.model == "tiny-random":
        model, tok = tiny_random_model(), ByteTokenizer()
    else:
        model, tok = load_pretrained(args.model), HFTokenizer(args.model)
    model.cfg.eos_token_id = -1  # never stop early: we want exactly N tokens
    ids = tok.encode(args.prompt)
    run(decode_cached, model, ids, 4)  # warm-up

    print(f"model={args.model} params={model.num_parameters / 1e6:.1f}M prompt_tokens={len(ids)}\n")
    print("| new tokens | no cache: total s | no cache: last-10 ms/tok | KV cache: total s | KV cache: last-10 ms/tok | speed-up | same tokens |")
    print("|---|---|---|---|---|---|---|")
    for n in [int(x) for x in args.lengths.split(",")]:
        naive_toks, naive_dt = run(decode_naive, model, ids, n)
        cache_toks, cache_dt = run(decode_cached, model, ids, n)
        tn, tc = sum(naive_dt), sum(cache_dt)
        print(
            f"| {n} | {tn:.2f} | {statistics.fmean(naive_dt[-10:]) * 1000:.1f} | {tc:.2f} | "
            f"{statistics.fmean(cache_dt[-10:]) * 1000:.1f} | {tn / tc:.1f}x | {naive_toks == cache_toks} |"
        )


if __name__ == "__main__":
    main()
