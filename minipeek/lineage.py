"""A document's lineage and an object's decomposition tree, on Mixpeek's routes and shapes
(api/collection/documents/controllers.py and documents/lineage/controllers.py):

    GET /v1/collections/{c}/documents/{d}/ancestors      every prior step, root first, the document itself left out
    GET /v1/collections/{c}/documents/{d}/descendants    the documents made directly from it (depth 1)
    GET /v1/collections/{c}/documents/{d}/lineage        DocumentLineageResponse: root, source, the chain, depth
    GET /v1/objects/{o}/documents                        every document made from a root object, by collection
    GET /v1/objects/{o}/decomposition-tree               the collections that hold them, by processing depth

The walk follows source_document_id up through every tier, as Mixpeek's walk_source_documents does.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


class LineageError(LookupError):
    pass


def _index(ns) -> dict[str, dict]:
    return {d["document_id"]: d for d in ns.all_documents() if d.get("document_id")}


def _lin(d: dict) -> dict:
    return {**((d.get("_internal") or {}).get("lineage") or {}),
            **{k: d[k] for k in ("root_object_id", "source_object_id", "source_document_id") if d.get(k)}}


def _doc(ns, svc, collection: str, document_id: str) -> tuple[dict, dict]:
    c = svc._get(ns, "collections", collection)
    d = next((x for x in ns.rows("collections", c["collection_id"]) if x.get("document_id") == document_id), None)
    if d is None:
        raise LineageError(f"Document {document_id} not found in collection {collection}")
    return c, d


def _public(d: dict) -> dict:
    from .service import public

    out = public(d)
    out.setdefault("document_blobs", [])
    return out


def ancestors(svc, ns, collection: str, document_id: str) -> list[dict]:
    _, d = _doc(ns, svc, collection, document_id)
    idx, chain, seen = _index(ns), [], {document_id}
    cur = d
    while _lin(cur).get("source_document_id") and _lin(cur)["source_document_id"] not in seen:
        nxt = idx.get(_lin(cur)["source_document_id"])
        if nxt is None:
            break
        seen.add(nxt["document_id"])
        chain.append(nxt)
        cur = nxt
    return [_public(x) for x in reversed(chain)]


def descendants(svc, ns, collection: str, document_id: str) -> list[dict]:
    _doc(ns, svc, collection, document_id)
    return [_public(x) for x in ns.all_documents() if _lin(x).get("source_document_id") == document_id]


def _iso(t) -> str | None:
    if isinstance(t, (int, float)):
        return datetime.fromtimestamp(t, timezone.utc).isoformat()
    return t


def _extractor(ns, collection_id: str) -> str | None:
    c = ns.find("collections", collection_id) or {}
    fe = c.get("feature_extractor") or {}
    return f"{fe.get('feature_extractor_name')}_{fe.get('version', 'v1')}" if fe.get("feature_extractor_name") else None


def _provenance(d: dict) -> dict | None:
    """The document's _internal.provenance, as Mixpeek's lineage answers it (null when it has none)."""
    return (d.get("_internal") or {}).get("provenance") or d.get("provenance")


def lineage(svc, ns, collection: str, document_id: str) -> dict:
    c, d = _doc(ns, svc, collection, document_id)
    lin = _lin(d)
    if not lin.get("root_object_id"):
        return {"document_id": document_id, "collection_id": c["collection_id"], "provenance": _provenance(d),
                "lineage": None, "depth": 0, "total_steps": 0,
                "message": "Document does not have lineage information"}
    chain = [*(ancestors(svc, ns, collection, document_id)), d]
    steps = [{"collection_id": x.get("collection_id"), "feature_extractor_id": _extractor(ns, x.get("collection_id")),
              "document_id": x.get("document_id"), "timestamp": _iso((x.get("_internal") or {}).get("created_at"))}
             for x in chain]
    src_doc = lin.get("source_document_id")
    src = next((x for x in chain if x.get("document_id") == src_doc), None)
    root_bucket = next((b["bucket_id"] for b in ns.list("buckets")
                        if any(o.get("object_id") == lin["root_object_id"] for o in ns.rows("buckets", b["bucket_id"]))), None)
    return {"document_id": document_id, "collection_id": c["collection_id"], "provenance": _provenance(d),
            "lineage": {"root_object_id": lin["root_object_id"], "root_bucket_id": root_bucket,
                        "source_type": "collection" if src_doc else "bucket",
                        "source_object_id": lin.get("source_object_id"), "source_document_id": src_doc,
                        "source_collection_id": lin.get("source_collection_id") or (src or {}).get("collection_id"),
                        "lineage_chain": steps},
            "depth": len(steps), "total_steps": len(steps)}


def _object_exists(ns, object_id: str) -> bool:
    return any(o.get("object_id") == object_id for b in ns.list("buckets") for o in ns.rows("buckets", b["bucket_id"]))


def _of_object(ns, object_id: str, collection_ids: list[str] | None = None) -> list[dict]:
    want = None
    if collection_ids:
        want = {(ns.find("collections", c) or {}).get("collection_id", c) for c in collection_ids}
    return [d for d in ns.all_documents() if _lin(d).get("root_object_id") == object_id
            and (want is None or d.get("collection_id") in want)]


def object_documents(ns, object_id: str, collection_ids: list[str] | None = None) -> dict:
    docs = _of_object(ns, object_id, collection_ids)
    if not docs and not _object_exists(ns, object_id):
        raise LineageError(f"Object {object_id} not found")
    cols: dict[str, dict] = {}
    for d in docs:
        c = cols.setdefault(d["collection_id"], {"document_count": 0, "sample_document_ids": []})
        c["document_count"] += 1
        if len(c["sample_document_ids"]) < 10:
            c["sample_document_ids"].append(d["document_id"])
    return {"root_object_id": object_id, "total_documents": len(docs), "collections": cols}


def decomposition_tree(ns, object_id: str, include_document_ids: bool = False) -> dict:
    docs = _of_object(ns, object_id)
    if not docs and not _object_exists(ns, object_id):
        raise LineageError(f"Object {object_id} not found")
    by: dict[str, list] = {}
    for d in docs:
        by.setdefault(d["collection_id"], []).append(d)

    def parent(cid):
        src = ((ns.find("collections", cid) or {}).get("source") or {})
        return (src.get("collection_ids") or [None])[0] if src.get("type") == "collection" else None

    def depth(cid, seen=()):
        p = parent(cid)
        return 1 if not p or p in seen else 1 + depth(p, (*seen, cid))
    root_bucket = next((b["bucket_id"] for b in ns.list("buckets")
                        if any(o.get("object_id") == object_id for o in ns.rows("buckets", b["bucket_id"]))), None)
    cols = []
    for cid, ds in by.items():
        c = ns.find("collections", cid) or {}
        e = {"collection_id": cid, "collection_name": c.get("collection_name"), "is_bucket_collection": False,
             "document_count": len(ds), "depth": depth(cid), "feature_extractor_id": _extractor(ns, cid),
             "parent_collection_id": parent(cid)}
        if include_document_ids:
            e["document_ids"] = [d["document_id"] for d in ds]
        cols.append(e)
    cols.sort(key=lambda e: (e["depth"], e["collection_name"] or ""))
    if root_bucket:  # as Cloud: the object itself, a point in its bucket's system collection, comes first
        from .service import bucket_collection_id
        from .store import SYSTEM

        cols.insert(0, {"collection_id": bucket_collection_id(root_bucket), "collection_name": SYSTEM + root_bucket,
                        "is_bucket_collection": True, "document_count": 1, "depth": 1,
                        "feature_extractor_id": "passthrough_extractor_v1", "parent_collection_id": None,
                        **({"document_ids": [object_id]} if include_document_ids else {})})
    return {"root_object_id": object_id, "root_bucket_id": root_bucket,
            "total_documents": sum(e["document_count"] for e in cols),
            "max_depth": max((e["depth"] for e in cols), default=0), "collections": cols}
