"""Load generator for the serving endpoints (cold / hot / concurrent).

    python bench/load_test.py --url http://127.0.0.1:8000 --scenario concurrent --clients 16
    python bench/load_test.py --url http://127.0.0.1:8001 --scenario hot --naive

cold       : time the very first request after start-up
hot        : N sequential requests, latency distribution
concurrent : N clients at once -> throughput, p50/p95, TTFT, and how many got 429/503
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from collections import Counter

import httpx

PROMPT = "Once upon a time in a small town by the sea,"


async def one(client: httpx.AsyncClient, url: str, max_new: int, naive: bool) -> dict:
    t0 = time.perf_counter()
    body = {"prompt": PROMPT, "max_new_tokens": max_new}
    if naive:
        r = await client.post(f"{url}/v1/generate", json=body)
        return {"status": r.status_code, "latency": time.perf_counter() - t0, "ttft": time.perf_counter() - t0,
                "tokens": r.json().get("usage", {}).get("completion_tokens", 0) if r.status_code == 200 else 0}
    ttft, tokens, status = None, 0, None
    async with client.stream("POST", f"{url}/v1/generate/stream", json=body) as r:
        status = r.status_code
        if status == 200:
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                ev = json.loads(line[6:])
                if ev["type"] == "token" and ttft is None:
                    ttft = time.perf_counter() - t0
                elif ev["type"] == "done":
                    tokens = ev["usage"]["completion_tokens"]
        else:
            await r.aread()
    return {"status": status, "latency": time.perf_counter() - t0, "ttft": ttft, "tokens": tokens}


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(p / 100 * (len(xs) - 1)))] if xs else float("nan")


def report(name: str, results: list[dict], wall: float) -> None:
    ok = [r for r in results if r["status"] == 200]
    lat = [r["latency"] for r in ok]
    ttft = [r["ttft"] for r in ok if r["ttft"] is not None]
    toks = sum(r["tokens"] for r in ok)
    print(f"\n== {name} ==")
    print(f"requests: {len(results)}  status: {dict(Counter(r['status'] for r in results))}  wall: {wall:.2f}s")
    if ok:
        print(f"latency  p50 {pct(lat, 50):.2f}s  p95 {pct(lat, 95):.2f}s  max {max(lat):.2f}s")
        if ttft:
            print(f"TTFT     p50 {pct(ttft, 50) * 1000:.0f}ms  p95 {pct(ttft, 95) * 1000:.0f}ms")
        print(f"throughput {toks / wall:.1f} tokens/s  ({statistics.fmean(r['tokens'] for r in ok):.0f} tokens/request)")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--scenario", choices=["cold", "hot", "concurrent"], default="concurrent")
    ap.add_argument("--clients", type=int, default=16)
    ap.add_argument("--requests", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--naive", action="store_true", help="target the phase-1 naive server")
    args = ap.parse_args()

    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as client:
        t0 = time.perf_counter()
        if args.scenario == "cold":
            results = [await one(client, args.url, args.max_new, args.naive)]
        elif args.scenario == "hot":
            results = [await one(client, args.url, args.max_new, args.naive) for _ in range(args.requests)]
        else:
            results = await asyncio.gather(*(one(client, args.url, args.max_new, args.naive) for _ in range(args.clients)))
        report(f"{args.scenario} ({'naive' if args.naive else 'served'})", results, time.perf_counter() - t0)


if __name__ == "__main__":
    asyncio.run(main())
