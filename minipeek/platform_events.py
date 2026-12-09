"""Platform events, as Mixpeek's GET /v1/events lists them: one resource.executed per retriever execution, carrying the
revision that ran (stages, collections, input schema and their hash), so a client can replay an execution through
POST /v1/retrievers/execute and get the same documents in the same order with the same scores.

Kept in process (the last MAX per namespace), not written to MVS: explore executes thousands of searches a minute and a
commit per search would cost more than the search. Mixpeek keeps them in mxp_platform_events; docs/PARITY.md lists the
difference.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from collections import defaultdict, deque

MAX = 5000
_EVENTS: dict[str, deque] = defaultdict(lambda: deque(maxlen=MAX))


def executed(ns, r: dict, execution_id: str, inputs: dict, document_ids: list) -> None:
    cfg = {"stages": copy.deepcopy(r.get("stages") or []), "collection_ids": list(r.get("collection_ids") or []),
           "input_schema": copy.deepcopy(r.get("input_schema") or {})}
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]
    _EVENTS[ns.id].append({"event_id": f"evt_{execution_id}", "event_type": "resource.executed", "namespace_id": ns.id,
                           "resource_type": "retriever", "resource_id": r.get("retriever_id"),
                           "created_at": time.time(),
                           "payload": {"execution_id": execution_id, "retriever_id": r.get("retriever_id"),
                                       "retriever_name": r.get("retriever_name"), "inputs": inputs,
                                       "result_count": len(document_ids),
                                       "pinned_revision": {"config": cfg, "config_hash": h}}})


def listing(ns, event_type: str | None = None, limit: int = 100, cursor: str | None = None) -> dict:
    rows = [e for e in reversed(_EVENTS[ns.id]) if not event_type or e["event_type"] == event_type]
    start = int(cursor or 0)
    page = rows[start: start + limit]
    more = start + limit < len(rows)
    return {"results": page, "has_more": more, "next_cursor": str(start + limit) if more else None,
            "pagination": {"total": len(rows)}}
