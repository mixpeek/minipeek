#!/usr/bin/env python3
"""Score the hosted registry's retriever on agent-turn questions (registry/evals.json).

    MIXPEEK_REGISTRY_KEY=... registry/eval.py [--retriever find] [--split tune|heldout|all] [--out scores.json]

For each question: hit@3 (a right answer in the top 3, what an agent reads), MRR, recall@10, F2@5, the latency of
the call and the bytes and tokens (bytes / 4) it returned, since an agent pays for every token of a turn. The held-out
third is chosen by a hash of the question, so it never moves when questions are added.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
os.environ.setdefault("MIXPEEK_TRAFFIC", "internal")  # Mixpeek's own run (minipeek/traffic.py)

HERE = Path(__file__).resolve().parent


def heldout(q: str) -> bool:
    return int(hashlib.sha256(q.encode()).hexdigest(), 16) % 3 == 0


def _traffic(h: dict) -> dict:
    """minipeek/traffic.py's rule, inline: this script runs under whichever python3 the scheduler finds, which may not
    have minipeek installed (12-09), so it imports only the standard library."""
    if os.environ.get("MIXPEEK_TRAFFIC", "").strip().lower() == "internal":
        h["X-Mixpeek-Traffic"] = "internal"
    return h


def run(api: str, key: str, ns: str, retriever: str, q: str, inputs: dict | None = None) -> tuple[list[str], float, int]:
    body = json.dumps({"inputs": {"query": q, **(inputs or {})}}).encode()
    r = urllib.request.Request(f"{api}/v1/retrievers/{retriever}/execute", data=body, method="POST",
                               headers=_traffic({"Authorization": f"Bearer {key}", "X-Namespace": ns,
                                                 "Content-Type": "application/json", "User-Agent": "minipeek"}))
    t = time.time()
    with urllib.request.urlopen(r, timeout=120) as f:
        raw = f.read()
    ms = (time.time() - t) * 1000
    docs = json.loads(raw).get("documents") or []
    return [f"{d.get('kind')}:{d.get('subject_id')}" for d in docs], ms, len(raw)


def score(got: list[str], want: set[str]) -> dict:
    rr = next((1.0 / (i + 1) for i, x in enumerate(got) if x in want), 0.0)
    top5 = got[:5]
    hit = len(set(top5) & want)
    p, r = (hit / len(top5) if top5 else 0.0), (hit / len(want) if want else 0.0)
    f2 = 5 * p * r / (4 * p + r) if p + r else 0.0
    return {"hit3": float(any(x in want for x in got[:3])), "mrr": rr, "recall10": len(set(got[:10]) & want) / len(want), "f2_5": f2}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default=os.environ.get("MIXPEEK_REGISTRY_API", "https://api.mixpeek.com"))
    ap.add_argument("--namespace", default=os.environ.get("MIXPEEK_REGISTRY_NAMESPACE", "model-registry"))
    ap.add_argument("--retriever", default="find")
    ap.add_argument("--split", default="all", choices=["tune", "heldout", "all"])
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    key = os.environ.get("MIXPEEK_REGISTRY_KEY")
    if not key:
        print("set MIXPEEK_REGISTRY_KEY")
        return 1
    qs = json.loads((HERE / "evals.json").read_text())["questions"]
    qs = [x for x in qs if a.split == "all" or heldout(x["q"]) == (a.split == "heldout")]
    rows = []
    for x in qs:
        got, ms, n = run(a.api, key, a.namespace, a.retriever, x["q"])
        rows.append({"q": x["q"], **score(got, set(x["expect"])), "ms": round(ms), "bytes": n, "top3": got[:3]})
    agg = {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in ("hit3", "mrr", "recall10", "f2_5")}
    agg.update(n=len(rows), p50_ms=sorted(r["ms"] for r in rows)[len(rows) // 2], tokens_per_turn=round(sum(r["bytes"] for r in rows) / len(rows) / 4))
    print(json.dumps(agg))
    for r in rows:
        if not r["hit3"]:
            print("  miss:", r["q"], "->", r["top3"])
    if a.out:
        Path(a.out).write_text(json.dumps({"retriever": a.retriever, "split": a.split, "summary": agg, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
