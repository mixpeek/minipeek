"""Confirm explore's finalists on Mixpeek itself.

explore climbs on this machine. With `mixpeek_api` set, its finalists (the winner, the runner-up and round 0) each
go to that Mixpeek as a namespace of their own: the manifest without its seed, then the documents minipeek built,
vectors and lineage included (Mixpeek's BYO upsert), so nothing is extracted or billed twice. The same searches run
through each namespace's retriever there, are scored the same way, and the winner is picked on Mixpeek's numbers.
The confirmed winner's namespace stays; the others are deleted.
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable

from .evaluate import _agg, score_query
from .push import PushError, _req, push_documents, push_manifest


def _sources(res: dict, field: str = "source") -> list:
    docs = res.get("documents") or res.get("results") or []
    out = []
    for d in docs:
        v = d.get(field)
        if v is None:
            v = (d.get("payload") or {}).get(field)
        if v is None:
            v = (d.get("metadata") or {}).get(field)
        out.append(v)
    return out


def confirm(svc, finalists: list[dict], queries: list[dict], qrels: dict[str, set], k: int, api: str,
            key: str | None = None, prefix: str = "mp", local_rank: Callable | None = None) -> dict[str, Any]:
    """finalists: [{label, id, namespace (a local namespace holding that decomposition alone)}].
    Returns {api, finalists: {label: {id, namespace, score, agree}}, seconds}."""
    key = key or os.environ.get("MIXPEEK_API_KEY")
    if not key:
        raise PushError("set MIXPEEK_API_KEY to confirm on Mixpeek")
    t0 = time.time()
    out: dict[str, Any] = {"api": api, "finalists": {}, "queries": len(queries)}
    for f in finalists:
        remote = f"{prefix}-{f['label']}"
        try:
            _req(api, key, None, "DELETE", f"/v1/namespaces/{remote}")
        except PushError:
            pass  # not there yet
        applied = push_manifest(svc, f["namespace"], api, key, target=remote, mode="create_missing", seed=False)
        if applied.get("failed_count") or applied.get("success") is False:
            raise PushError(f"{remote}: manifest refused: {applied.get('errors')}")
        pushed = push_documents(svc, f["namespace"], api, key, target=remote)
        time.sleep(2)  # the upserts become searchable
        rows, agree = [], 0
        for q in queries:
            t = time.time()
            got = _sources(_req(api, key, remote, "POST", "/v1/retrievers/search/execute",
                                {"inputs": q["query_input"]}))[:k]
            rows.append({**score_query(got, qrels.get(q["query_id"], set()), k), "ms": (time.time() - t) * 1000})
            if local_rank is not None:
                agree += list(local_rank(f, q))[:k] == got
        s = _agg(rows)
        out["finalists"][f["label"]] = {"id": f["id"], "namespace": remote,
                                        "documents": sum(c["documents"] for c in pushed["collections"].values()),
                                        "score": {m: s.get(m) for m in ("f1", "f2", "precision", "recall", "ndcg10", "mrr")},
                                        "p95_ms": s.get("p95_ms"),
                                        **({"same_top_k_as_local": f"{agree} of {len(queries)}"} if local_rank else {})}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def drop(api: str, namespaces: list[str], key: str | None = None) -> None:
    key = key or os.environ.get("MIXPEEK_API_KEY")
    for n in namespaces:
        try:
            _req(api, key, None, "DELETE", f"/v1/namespaces/{n}")
        except PushError:
            pass
