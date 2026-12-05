"""Counters every explore round reads: where the time went and what it cost, measured rather than guessed.

    with profile.phase("embed"): ...        # wall seconds per phase
    profile.count("rerank_pairs", 30)       # model work: embeddings computed, cache hits, rerank pairs, LLM calls
    snap = profile.snapshot(); ...; profile.since(snap)   # what one round added
"""

from __future__ import annotations

import resource
import sys
import threading
import time
from contextlib import contextmanager

PHASES: dict[str, float] = {}
COUNTS: dict[str, float] = {}
# USD per million tokens (input, output), for the models llm.py defaults to; a model not listed costs nothing here
PRICES = {"gpt-4o-mini": (0.15, 0.60), "gemini-2.5-flash": (0.30, 2.50), "gemini-2.5-flash-lite": (0.10, 0.40),
          "claude-haiku": (1.0, 5.0)}


@contextmanager
def phase(name: str):
    t = time.perf_counter()
    try:
        yield
    finally:
        PHASES[name] = PHASES.get(name, 0.0) + time.perf_counter() - t


_LOCK = threading.Lock()


def count(name: str, n: float = 1) -> None:
    with _LOCK:  # judge calls run on a few threads
        COUNTS[name] = COUNTS.get(name, 0) + n


def llm_usage(model: str, tokens_in: int, tokens_out: int) -> None:
    count("llm_calls")
    count("llm_tokens_in", tokens_in)
    count("llm_tokens_out", tokens_out)
    p = next((v for k, v in PRICES.items() if model and model.startswith(k)), None)
    if p:
        count("llm_usd", tokens_in / 1e6 * p[0] + tokens_out / 1e6 * p[1])


def rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1 << 20) if sys.platform == "darwin" else r / 1024, 1)


def snapshot() -> tuple[dict, dict, float, float]:
    return dict(PHASES), dict(COUNTS), time.perf_counter(), time.process_time()


def since(snap) -> dict:
    p0, c0, t0, cpu0 = snap
    phases = {k: round(v - p0.get(k, 0.0), 3) for k, v in PHASES.items() if v - p0.get(k, 0.0) > 0.0005}
    counts = {k: round(v - c0.get(k, 0), 6) for k, v in COUNTS.items() if v - c0.get(k, 0)}
    return {"wall_s": round(time.perf_counter() - t0, 3), "cpu_s": round(time.process_time() - cpu0, 3),
            "phases_s": phases, "counts": counts, "peak_rss_mb": rss_mb()}
