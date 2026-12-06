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
        applied = push_manifest(svc, f["namespace"], api, key, target=remote, mode="create_missing", seed=False, carry=True)
        if applied.get("failed_count") or applied.get("success") is False:
            # this Mixpeek can't build that decomposition (an extractor it has no credentials for, say): the others
            # are still confirmed, and the record says why this one wasn't
            out["finalists"][f["label"]] = {"id": f["id"], "namespace": remote,
                                            "error": f"manifest refused: {str(applied.get('errors'))[:400]}"}
            continue
        pushed = push_documents(svc, f["namespace"], api, key, target=remote)
        # documents written by upsert get no BM25 entries until a forced ensure-indexes backfills the text index
        _req(api, key, None, "POST", f"/v1/namespaces/{remote}/ensure-indexes", {}, query="?force_rebuild=true")
        # a forced rebuild runs in the background: search until two passes in a row return the same results
        settle = float(os.environ.get("MINIPEEK_CONFIRM_SETTLE_S") or 3)
        prev, passes = None, 0
        try:
            while True:
                got, ms = [], []
                for q in queries:
                    t = time.time()
                    got.append(_sources(_req(api, key, remote, "POST", "/v1/retrievers/search/execute",
                                             {"inputs": q["query_input"]}))[:k])
                    ms.append((time.time() - t) * 1000)
                passes += 1
                if got == prev or passes >= 6:
                    break
                prev = got
                time.sleep(settle)
        except PushError as ex:
            # Mixpeek built it and refused a search (a reranker whose window holds no text, say): the others are
            # still confirmed, and the record says which search failed and why
            out["finalists"][f["label"]] = {"id": f["id"], "namespace": remote,
                                            "error": f"search refused on Mixpeek: {str(ex)[:400]}"}
            continue
        rows = [{**score_query(g, qrels.get(q["query_id"], set()), k), "ms": m} for q, g, m in zip(queries, got, ms)]
        same_set = same_order = 0
        if local_rank is not None:
            for q, g in zip(queries, got):
                mine = list(local_rank(f, q))[:k]
                same_set += set(mine) == set(g)
                same_order += mine == g
        s = _agg(rows)
        out["finalists"][f["label"]] = {"id": f["id"], "namespace": remote,
                                        "documents": sum(c["documents"] for c in pushed["collections"].values()),
                                        "score": {m: s.get(m) for m in ("f1", "f2", "precision", "recall", "ndcg10", "mrr")},
                                        "p95_ms": s.get("p95_ms"),
                                        "passes": passes,
                                        **({"same_top_k_as_local": f"{same_set} of {len(queries)}",
                                            "same_order_as_local": f"{same_order} of {len(queries)}"} if local_rank else {})}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def drop(api: str, namespaces: list[str], key: str | None = None) -> None:
    key = key or os.environ.get("MIXPEEK_API_KEY")
    for n in namespaces:
        try:
            _req(api, key, None, "DELETE", f"/v1/namespaces/{n}")
        except PushError:
            pass
