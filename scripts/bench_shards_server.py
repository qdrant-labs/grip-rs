#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx>=0.28,<1"]
# ///
"""Benchmark a running sparse-shards-server.

The script does not start the server. For a cold-cache result, restart the server first:
its block cache is empty at every start.

Phases:
  1. Cold pass: every distinct query once, one at a time. This shows what a query costs
     when the disk cache has not seen it yet. If --groundtruth is given, recall is
     computed from this pass.
  2. Load levels: for each concurrency, send --requests queries (cycling over the distinct
     queries) and report QPS and latency. The cache is warm by now, so a repeat of the
     cold pass shows the warm cost.
  3. Totals: how the server cache and the object store moved during the whole run.

Every phase also reports what the server says it did for each query (route, fetch and
score time, requests sent to the object store, cache hits).
"""

import argparse
import asyncio
import math
import statistics
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import httpx


class Sample(NamedTuple):
    latency_ms: float
    ok: bool
    ids: list[int]
    stats: dict[str, Any]


@dataclass
class Config:
    url: str
    queries: Path
    n_queries: int
    requests: int
    levels: list[int]
    top_k: int
    options: dict[str, Any]
    ground_truth: Path | None


def parse_args() -> Config:
    p = argparse.ArgumentParser(description="Benchmark a running sparse-shards-server.")
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--queries", type=Path, default=Path("crates/grip-rs/data/queries.bin"))
    p.add_argument("--n-queries", type=int, default=200, help="distinct queries to cycle over")
    p.add_argument("--requests", type=int, default=1000, help="requests for each load level")
    p.add_argument("--levels", type=int, nargs="+", default=[1, 4, 16, 64])
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument(
        "--groundtruth",
        type=Path,
        help="TSV of the exact neighbours (query, document, rank, score), to report recall",
    )
    p.add_argument("--p", type=int, help="shards per query (fixed). Default: the server's setting")
    p.add_argument("--alpha", type=float, help="select by score: alpha (needs --p-min and --p-max)")
    p.add_argument("--p-min", type=int)
    p.add_argument("--p-max", type=int)
    a = p.parse_args()

    options: dict[str, Any] = {}
    if a.p is not None:
        options["p"] = a.p
    if a.alpha is not None:
        options["alpha"] = a.alpha
        options["p_min"] = a.p_min
        options["p_max"] = a.p_max
    return Config(a.url, a.queries, a.n_queries, a.requests, a.levels, a.top_k, options, a.groundtruth)


def read_queries(path: Path, limit: int) -> list[dict[str, list]]:
    """Read the first `limit` vectors of a Seismic binary file."""
    queries = []
    with path.open("rb") as f:
        (total,) = struct.unpack("<I", f.read(4))
        for _ in range(min(total, limit)):
            (length,) = struct.unpack("<I", f.read(4))
            indices = struct.unpack(f"<{length}I", f.read(4 * length))
            values = struct.unpack(f"<{length}f", f.read(4 * length))
            queries.append({"indices": list(indices), "values": list(values)})
    return queries


def read_ground_truth(path: Path, n_queries: int) -> list[list[int]]:
    """Exact neighbours of each query, best first. A line is: query, document, rank, score."""
    ranked: dict[int, list[tuple[int, int]]] = {}
    for line in path.read_text().splitlines():
        query, doc, rank, _ = line.split("\t")
        if int(query) < n_queries:
            ranked.setdefault(int(query), []).append((int(rank), int(doc)))
    if len(ranked) < n_queries:
        raise SystemExit(f"{path} has ground truth for {len(ranked)} queries, expected {n_queries}")
    return [[doc for _, doc in sorted(ranked[q])] for q in range(n_queries)]


async def timed_search(client: httpx.AsyncClient, query: dict, cfg: Config) -> Sample:
    body = {**query, "top_k": cfg.top_k, **cfg.options}
    start = time.perf_counter()
    try:
        r = await client.post("/search", json=body)
    except httpx.HTTPError:
        return Sample((time.perf_counter() - start) * 1000, False, [], {})
    ms = (time.perf_counter() - start) * 1000
    if r.status_code != 200:
        return Sample(ms, False, [], {})
    out = r.json()
    return Sample(ms, True, [h["id"] for h in out["hits"]], out["stats"])


async def run_level(cfg: Config, queries: list[dict], concurrency: int, n: int) -> tuple[list[Sample], float]:
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=cfg.url.rstrip("/"), timeout=120, limits=limits) as client:
        slots = asyncio.Semaphore(concurrency)

        async def one(i: int) -> Sample:
            async with slots:
                return await timed_search(client, queries[i % len(queries)], cfg)

        start = time.perf_counter()
        samples = await asyncio.gather(*(one(i) for i in range(n)))
        return list(samples), time.perf_counter() - start


def pct(values: list[float], q: int) -> float:
    if len(values) < 2:
        return values[0] if values else math.nan
    return statistics.quantiles(values, n=100, method="inclusive")[q - 1]


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else math.nan


def server_summary(samples: list[Sample]) -> dict[str, float]:
    st = [s.stats for s in samples if s.ok]
    needed = sum(x["blocks_needed"] for x in st)
    from_cache = sum(x["blocks_from_cache"] for x in st)
    return {
        "route_ms": mean([x["route_ms"] for x in st]),
        "fetch_ms": mean([x["fetch_ms"] for x in st]),
        "score_ms": mean([x["score_ms"] for x in st]),
        "shards": mean([x["shards_selected"] for x in st]),
        "blocks": mean([x["blocks_needed"] for x in st]),
        "cache_pct": 100 * from_cache / needed if needed else math.nan,
        "requests": mean([x["requests"] for x in st]),
        "waves": mean([x["waves"] for x in st]),
        "no_read_pct": 100 * sum(x["requests"] == 0 for x in st) / len(st) if st else math.nan,
    }


def print_latency(title: str, samples: list[Sample], elapsed: float | None = None) -> None:
    good = [s for s in samples if s.ok]
    lat = [s.latency_ms for s in good]
    line = (
        f"{title}: {len(good)} ok, {len(samples) - len(good)} failed | "
        f"mean {mean(lat):.1f} ms, p50 {pct(lat, 50):.1f}, p95 {pct(lat, 95):.1f}, p99 {pct(lat, 99):.1f}"
    )
    if elapsed:
        line += f" | {len(good) / elapsed:.0f} QPS"
    print(line)


def print_server(samples: list[Sample]) -> None:
    s = server_summary(samples)
    print(
        f"  server per query: route {s['route_ms']:.2f} ms, fetch {s['fetch_ms']:.2f} ms, "
        f"score {s['score_ms']:.2f} ms | {s['shards']:.0f} shards, {s['blocks']:.0f} blocks "
        f"({s['cache_pct']:.0f}% from cache) | {s['requests']:.1f} requests, "
        f"{s['waves']:.2f} waves | {s['no_read_pct']:.0f}% of queries needed no read"
    )


def recall(samples: list[Sample], truth: list[list[int]]) -> list[float]:
    out = []
    for s, expected in zip(samples, truth, strict=True):
        k = len(expected)
        out.append(len(set(s.ids[:k]) & set(expected)) / k if s.ok else 0.0)
    return out


async def read_stats(cfg: Config) -> dict | None:
    async with httpx.AsyncClient(base_url=cfg.url.rstrip("/"), timeout=10) as client:
        try:
            return (await client.get("/stats")).json()
        except httpx.HTTPError:
            return None


async def run_bench(cfg: Config) -> int:
    before = await read_stats(cfg)
    if before is None:
        print("The server does not answer. Is it running?")
        return 1
    c = before["cache"]
    print(
        f"server: {before['documents']} documents in {before['shards']} shards | "
        f"cache {c['used_blocks']}/{c['capacity_blocks']} blocks used, "
        f"{before['queries']} queries served so far | options: {cfg.options or 'server defaults'}"
    )
    if before["queries"] > 0 or c["used_blocks"] > 0:
        print("note: the cache is not empty, so the 'cold pass' below is not fully cold. Restart the server for that.")
    print()

    queries = read_queries(cfg.queries, cfg.n_queries)
    truth = read_ground_truth(cfg.ground_truth, len(queries)) if cfg.ground_truth else None

    print("== Cold pass: each query once, one at a time ==")
    cold, elapsed = await run_level(cfg, queries, 1, len(queries))
    print_latency("cold", cold, elapsed)
    print_server(cold)
    if truth is not None:
        r = recall(cold, truth)
        print(f"  recall@{len(truth[0])}: mean {mean(r):.4f}, p5 {pct(r, 5):.2f}, p25 {pct(r, 25):.2f}, p50 {pct(r, 50):.2f}")
    print()

    print("== Load levels (cache is warm from here on) ==")
    any_failed = any(not s.ok for s in cold)
    for conc in cfg.levels:
        samples, elapsed = await run_level(cfg, queries, conc, cfg.requests)
        any_failed |= any(not s.ok for s in samples)
        print_latency(f"concurrency {conc:>3}", samples, elapsed)
        print_server(samples)
    print()

    after = await read_stats(cfg)
    if after is not None:
        ca, cb = after["cache"], before["cache"]
        oa, ob = after["object_store"], before["object_store"]
        print("== Totals during this run ==")
        print(
            f"cache: {ca['hits'] - cb['hits']} block hits, {ca['misses'] - cb['misses']} misses, "
            f"{ca['evictions'] - cb['evictions']} evictions, {ca['used_blocks']}/{ca['capacity_blocks']} blocks used"
        )
        print(
            f"object store: {oa['requests'] - ob['requests']} requests, "
            f"{(oa['bytes_fetched'] - ob['bytes_fetched']) / 1e6:.1f} MB read, "
            f"{oa['blocks_piggybacked'] - ob['blocks_piggybacked']} blocks shared between queries"
        )
    return 1 if any_failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run_bench(parse_args())))
