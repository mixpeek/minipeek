"""Object writes beyond create, on Mixpeek's routes and semantics (api/buckets/objects):

    PUT    /v1/buckets/{b}/objects/{o}                key_prefix, skip_duplicates and metadata: a metadata key the
                                                      object holds inside its own metadata is updated there, any
                                                      other is set at the object's root; nothing is reprocessed
    DELETE /v1/buckets/{b}/objects/{o}                the object and every document made from it, answered 204
    POST   /v1/buckets/{b}/objects/bulk-soft-delete   object_ids (1 to 5000), reason, lifecycle_state ("disabled"),
                                                      source ("bulk_purge"): records are kept, the object and every
                                                      document whose lineage roots at it are marked
                                                      (_internal.lifecycle_state, _internal.metadata.soft_delete),
                                                      and retrieval leaves them out
    POST   /v1/buckets/{b}/objects/aggregate          the documents' aggregation (doc_queries.py) over objects
"""
from __future__ import annotations

from datetime import datetime, timezone

from . import doc_queries as dq


class ObjectError(ValueError):
    def __init__(self, msg: str, status: int = 422):
        super().__init__(msg)
        self.status = status


def _row(svc, ns, bucket: str, object_id: str) -> tuple[dict, dict]:
    b = svc._get(ns, "buckets", bucket)
    row = next((r for r in ns.rows("buckets", b["bucket_id"]) if r["object_id"] == object_id), None)
    if row is None:
        raise ObjectError(f"object '{object_id}' not found", 404)
    return b, row


def update(svc, ns, bucket: str, object_id: str, body: dict) -> dict:
    b, row = _row(svc, ns, bucket, object_id)
    unknown = set(body or {}) - {"key_prefix", "metadata", "skip_duplicates"}
    if unknown:
        raise ObjectError(f"PUT takes key_prefix, metadata and skip_duplicates; got {sorted(unknown)}")
    new = dict(row)
    if "key_prefix" in body:
        new["key_prefix"] = body["key_prefix"]
    if body.get("skip_duplicates") is not None:
        new["skip_duplicates"] = body["skip_duplicates"]
    own = dict(row.get("metadata") or {})
    for k, v in (body.get("metadata") or {}).items():
        if k in own:
            own[k] = v
        else:
            new[k] = v
    new["metadata"] = own
    new["updated_at"] = datetime.now(timezone.utc).timestamp()
    ns.upsert_rows("buckets", b["bucket_id"], [new], "object_id")
    return svc.object_view(ns, new, count=True)


def _derived(ns, object_id: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for c in ns.list("collections"):
        rows = [d for d in ns.rows("collections", c["collection_id"]) if d.get("root_object_id") == object_id]
        if rows:
            out[c["collection_id"]] = rows
    return out


def delete(svc, ns, bucket: str, object_id: str) -> None:
    b, _ = _row(svc, ns, bucket, object_id)
    for cid in _derived(ns, object_id):
        ns.write_rows("collections", cid, [d for d in ns.rows("collections", cid) if d.get("root_object_id") != object_id])
    ns.write_rows("buckets", b["bucket_id"], [r for r in ns.rows("buckets", b["bucket_id"]) if r["object_id"] != object_id])


def soft_delete(svc, ns, bucket: str, body: dict) -> dict:
    b = svc._get(ns, "buckets", bucket)
    ids = (body or {}).get("object_ids")
    if not isinstance(ids, list) or not 1 <= len(ids) <= 5000:
        raise ObjectError("object_ids holds 1 to 5000 ids")
    if not (body or {}).get("reason"):
        raise ObjectError("reason is required (the audit trail)")
    state = body.get("lifecycle_state") or "disabled"
    marker = {"reason": body["reason"], "timestamp": datetime.now(timezone.utc).isoformat(),
              "source": body.get("source") or "bulk_purge", "lifecycle_state": state}
    want = set(ids)
    rows = ns.rows("buckets", b["bucket_id"])
    hit = [{**r, "lifecycle_state": state, "soft_delete": marker} for r in rows if r["object_id"] in want]
    if hit:
        ns.upsert_rows("buckets", b["bucket_id"], hit, "object_id")
    flipped = {r["object_id"] for r in hit}
    fed = [c for c in ns.list("collections") if b["bucket_id"] in ((c.get("source") or {}).get("bucket_ids") or [])]
    for c in ns.list("collections"):
        docs = [d for d in ns.rows("collections", c["collection_id"]) if d.get("root_object_id") in flipped]
        if docs:
            for d in docs:
                internal = dict(d.get("_internal") or {})
                internal["lifecycle_state"] = state
                internal["metadata"] = {**(internal.get("metadata") or {}), "soft_delete": marker}
                d["_internal"] = internal
            ns.upsert_rows("collections", c["collection_id"], docs, "document_id")
    return {"soft_deleted": len(hit), "requested": len(ids), "collections": len(fed)}


def live(d: dict) -> bool:
    """Whether retrieval sees a document: not soft-deleted (its _internal.lifecycle_state is active or unset)."""
    return ((d.get("_internal") or {}).get("lifecycle_state") or "active") == "active"


def aggregate(svc, ns, bucket: str, req: dict) -> dict:
    dq._check(req)
    b = svc._get(ns, "buckets", bucket)
    view = _BucketAsCollection(ns, b)
    out = dq.aggregate(_Svc(view), view, b["bucket_id"], req)
    out["query_info"] = {k: v for k, v in out["query_info"].items() if k != "collection_id"} | {"bucket_id": b["bucket_id"]}
    return out


class _BucketAsCollection:
    """The bucket's objects seen through the documents' aggregation, which reads ns.rows('collections', id)."""

    def __init__(self, ns, b):
        self.ns, self.b = ns, b

    def rows(self, kind, ident):
        return self.ns.rows("buckets", self.b["bucket_id"])


class _Svc:
    def __init__(self, view):
        self.view = view

    def _get(self, ns, kind, ident):
        return {"collection_id": self.view.b["bucket_id"]}
