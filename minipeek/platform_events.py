"""The change feed, as Mixpeek's GET /v1/events lists it (ListEventsResponse of ChangeEventResponse): one ordered
sequence (seq) across the store, narrowed to a namespace by X-Namespace, read in ascending seq after a cursor.

minipeek records the changes Mixpeek records for the calls it serves: collection.created, cluster.created,
taxonomy.created, object.created, collection.documents.written (a batch's writes), and resource.executed (a
retriever execution, carrying the revision that ran, so a client can replay it through POST /v1/retrievers/execute
and get the same documents in the same order with the same scores). Payloads follow the ones Mixpeek emits.

Kept in process (the last MAX events), not written to MVS: explore executes thousands of searches a minute and a
commit per search would cost more than the search. Mixpeek keeps them for 90 days; docs/PARITY.md lists the
difference.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import itertools
import json
import threading
from collections import deque
from datetime import datetime, timezone

MAX = 20000
_FEED: deque = deque(maxlen=MAX)
_SEQ = itertools.count(1)
_LOCK = threading.Lock()


def _cursor(seq: int) -> str:
    return base64.b64encode(json.dumps({"seq": seq}).encode()).decode()


def _after(cursor: str | None) -> int:
    if not cursor:
        return 0
    try:
        return int(json.loads(base64.b64decode(cursor))["seq"])
    except (ValueError, KeyError, TypeError):
        from .service import ApiError

        raise ApiError(400, "cursor: not a cursor this feed gave out") from None


def change(ns, event_type: str, operation: str, payload: dict, resource_type: str | None = None) -> None:
    """Record one change. resource_type is event_type's first segment unless given (resource.executed names the
    executed resource's type)."""
    with _LOCK:
        seq = next(_SEQ)
        _FEED.append({"seq": seq, "cursor": _cursor(seq), "namespace_id": getattr(ns, "id", None),
                      "event_type": event_type, "resource_type": resource_type or event_type.split(".")[0],
                      "operation": operation, "payload": payload, "trace_id": None,
                      "created_at": datetime.now(timezone.utc).isoformat()})


def executed(ns, r: dict, execution_id: str, inputs: dict, document_ids: list) -> None:
    cfg = {"stages": copy.deepcopy(r.get("stages") or []), "collection_ids": list(r.get("collection_ids") or []),
           "input_schema": copy.deepcopy(r.get("input_schema") or {})}
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]
    change(ns, "resource.executed", "other",
           {"namespace_id": ns.id, "resource_type": "retriever", "resource_id": r.get("retriever_id"),
            "event": "executed", "execution_id": execution_id, "retriever_id": r.get("retriever_id"),
            "retriever_name": r.get("retriever_name"), "inputs": inputs, "output_count": len(document_ids),
            "result_count": len(document_ids), "pinned_revision": {"config": cfg, "config_hash": h}},
           resource_type="retriever")


def listing(ns, event_type: str | None = None, limit: int = 100, cursor: str | None = None,
            collection_id: str | None = None) -> dict:
    after = _after(cursor)
    with _LOCK:
        rows = [e for e in _FEED if e["seq"] > after and (ns is None or e["namespace_id"] == ns.id)
                and (not event_type or e["event_type"] == event_type)
                and (not collection_id or (e["payload"] or {}).get("collection_id") == collection_id)]
    page = rows[:max(int(limit), 1)]
    return {"results": page, "next_cursor": page[-1]["cursor"] if page else cursor,
            "has_more": len(rows) > len(page), "missing_seqs": []}
