"""Editing a collection's documents in bulk, on Mixpeek's routes and shapes (api/collection/documents/controllers.py):

    PATCH  /v1/collections/{c}/documents/bulk     the same update_data on every document the filters match; answered
                                                  with a task, as Cloud enqueues it (GET /v1/tasks/{id} has
                                                  updated_count)
    POST   /v1/collections/{c}/documents/batch    `updates` [{document_id, update_data}] (at most 1000, per-document
                                                  results), or `filters` + `update_data`
    DELETE /v1/collections/{c}/documents/batch    `document_ids` or `filters`, with an optional reason
    PUT    /v1/collections/{c}/documents/{d}      the document's own fields replaced; ids, system fields and vectors kept

An update never touches document_id, collection_id, _internal, _vectors, object_id, bucket_id or created_at; in
`metadata` a key set to null is removed, as Mixpeek's patch does.
"""
from __future__ import annotations

import secrets
import time
from typing import Any

from .doc_queries import coerce_filters
from .filters import matches

FIXED = ("document_id", "collection_id", "_internal", "_vectors", "object_id", "bucket_id", "created_at",
         "root_object_id", "source_object_id", "source_document_id")
MAX_BATCH = 1000
# task_id -> its record, for GET /v1/tasks/{task_id}
TASKS: dict[str, dict] = {}


class EditError(ValueError):
    pass


def _merge(doc: dict, data: dict) -> dict:
    if not isinstance(data, dict):
        raise EditError("update_data must be an object")
    out = dict(doc)
    for k, v in data.items():
        if k in FIXED:
            continue
        if k == "metadata" and isinstance(v, dict):
            md = dict(out.get("metadata") or {})
            for mk, mv in v.items():
                if mv is None:
                    md.pop(mk, None)
                else:
                    md[mk] = mv
            out["metadata"] = md
        else:
            out[k] = v
    return out


def _cid(svc, ns, collection: str) -> str:
    return svc._get(ns, "collections", collection)["collection_id"]


def _task(kind: str, ns, outputs: dict) -> str:
    tid = f"task_{secrets.token_hex(8)}"
    TASKS[tid] = {"task_id": tid, "task_type": kind, "status": "COMPLETED", "inputs": None, "outputs": outputs,
                  "additional_data": {"namespace_id": ns.id, **outputs}, "error": None, "cancellation": None,
                  "queue_position": None, "estimated_wait_minutes": None, "created_at": time.time()}
    return tid


def _update_where(ns, cid: str, filters, data: dict) -> int:
    f = coerce_filters(filters)
    rows = ns.rows("collections", cid)
    changed = [_merge(r, data) for r in rows if matches(r, f)]
    if changed:
        ns.upsert_rows("collections", cid, changed, "document_id")
    return len(changed)


def bulk(svc, ns, collection: str, body: dict) -> dict:
    if not isinstance(body, dict) or not isinstance(body.get("update_data"), dict):
        raise EditError("update_data is required")
    cid = _cid(svc, ns, collection)
    n = _update_where(ns, cid, body.get("filters"), body["update_data"])
    tid = _task("api_collection_documents_bulk_update", ns, {"collection_id": cid, "updated_count": n})
    return {"task_id": tid, "status": "PENDING", "updated_count": None,
            "message": f"Bulk update enqueued. Poll GET /v1/tasks/{tid} for status and updated_count."}


def batch_update(svc, ns, collection: str, body: dict) -> dict:
    cid = _cid(svc, ns, collection)
    ups = body.get("updates")
    if ups is not None:
        if not isinstance(ups, list) or not ups or len(ups) > MAX_BATCH:
            raise EditError(f"updates holds 1 to {MAX_BATCH} {{document_id, update_data}}")
        rows = {r["document_id"]: r for r in ns.rows("collections", cid)}
        results, changed = [], []
        for u in ups:
            did = (u or {}).get("document_id")
            if did not in rows:
                results.append({"document_id": did, "success": False,
                                "error": f"document '{did}' not found in collection {collection}"})
                continue
            try:
                new = _merge(rows[did], u.get("update_data") or {})
            except EditError as e:
                results.append({"document_id": did, "success": False, "error": str(e)})
                continue
            rows[did] = new
            changed.append(new)
            results.append({"document_id": did, "success": True, "error": None})
        if changed:
            ns.upsert_rows("collections", cid, changed, "document_id")
        ok = sum(r["success"] for r in results)
        return {"updated_count": ok, "failed_count": len(results) - ok, "results": results,
                "message": f"updated {ok} of {len(results)} documents"}
    if body.get("filters") is None or not isinstance(body.get("update_data"), dict):
        raise EditError("send updates [{document_id, update_data}], or filters and update_data")
    n = _update_where(ns, cid, body["filters"], body["update_data"])
    return {"updated_count": n, "failed_count": 0, "results": [], "message": f"updated {n} documents"}


def batch_delete(svc, ns, collection: str, body: dict) -> dict:
    cid = _cid(svc, ns, collection)
    ids, filters = body.get("document_ids"), body.get("filters")
    if (ids is None) == (filters is None):
        raise EditError("send document_ids or filters")
    rows = ns.rows("collections", cid)
    if ids is not None:
        if not isinstance(ids, list) or not ids or len(ids) > MAX_BATCH:
            raise EditError(f"document_ids holds 1 to {MAX_BATCH} ids")
        have = {r["document_id"] for r in rows}
        gone = [i for i in ids if i in have]
        results = [{"document_id": i, "success": i in have, "error": None if i in have else "not found"} for i in ids]
    else:
        f = coerce_filters(filters)
        gone = [r["document_id"] for r in rows if matches(r, f)]
        results = []
    drop = set(gone)
    ns.write_rows("collections", cid, [r for r in rows if r["document_id"] not in drop])
    failed = sum(1 for r in results if not r["success"])
    return {"task_id": None, "status": "COMPLETED", "deleted_count": len(gone), "failed_count": failed,
            "results": results, "limits": None,
            "message": f"deleted {len(gone)} documents" + (f" ({body['reason']})" if body.get("reason") else "")}


def replace(svc, ns, collection: str, document_id: str, body: dict) -> dict:
    from .service import ApiError, public

    if not isinstance(body, dict):
        raise EditError("the body is the document's fields")
    cid = _cid(svc, ns, collection)
    old = next((r for r in ns.rows("collections", cid) if r["document_id"] == document_id), None)
    if old is None:
        raise ApiError(404, f"document '{document_id}' not found")
    new = {**{k: v for k, v in old.items() if k in FIXED}, **{k: v for k, v in body.items() if k not in FIXED}}
    ns.write_rows("collections", cid, [new if r["document_id"] == document_id else r for r in ns.rows("collections", cid)])
    return public(new)


def task(task_id: str) -> dict | None:
    t = TASKS.get(task_id)
    return {k: v for k, v in t.items() if k != "created_at"} if t else None
