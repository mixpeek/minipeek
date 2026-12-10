"""A bucket's source adapter, on Mixpeek's routes and answers (api/buckets/source_adapter):

    GET  /v1/buckets/{b}/source-adapter/status    {enabled, adapter_type, events_buffered, events_processed_24h,
                                                  events_failed_24h, last_flush_at, last_error, webhook_url}
    POST /v1/buckets/{b}/source-adapter/refresh   a pull adapter copies its source into the bucket as objects,
                                                  skipping what an earlier refresh copied, and submits a batch:
                                                  `collection` (source_collection_id, source_filters) turns documents
                                                  into objects with source_details naming where each came from;
                                                  `bucket` (source_bucket_ids) copies objects

Webhook adapters (mux, iconik, generic_webhook) receive an outside service's events on Cloud; minipeek has no
public URL for them, so their status says so and refresh is refused, as Cloud refuses it for a webhook type.
"""
from __future__ import annotations

import json
import os
import time

from .doc_queries import coerce_filters
from .filters import matches

PULL = ("collection", "bucket")
SKIP = ("document_id", "collection_id", "_internal", "_vectors", "object_id", "bucket_id", "blobs", "created_at",
        "root_object_id", "source_object_id", "source_document_id", "score", "status", "last_batch_id", "updated_at",
        "lifecycle_state", "soft_delete")


class AdapterError(ValueError):
    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


def _state(ns, bucket_id: str) -> dict:
    p = ns.dir / "adapters.json"
    return (json.loads(p.read_text()) if p.exists() else {}).get(bucket_id, {})


def _save_state(ns, bucket_id: str, st: dict) -> None:
    p = ns.dir / "adapters.json"
    allst = json.loads(p.read_text()) if p.exists() else {}
    allst[bucket_id] = st
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(allst))
    os.replace(tmp, p)


def _cfg(svc, ns, bucket: str) -> tuple[dict, dict]:
    b = svc._get(ns, "buckets", bucket)
    cfg = b.get("source_adapter")
    if not cfg:
        raise AdapterError(f"bucket '{b['bucket_name']}' has no source adapter")
    return b, cfg


def status(svc, ns, bucket: str) -> dict:
    b, cfg = _cfg(svc, ns, bucket)
    st = _state(ns, b["bucket_id"])
    day = time.time() - 86400
    return {"enabled": cfg.get("enabled", True), "adapter_type": cfg.get("adapter_type"), "events_buffered": 0,
            "events_processed_24h": sum(n for t, n in st.get("runs", []) if t >= day), "events_failed_24h": 0,
            "last_flush_at": st.get("last_flush_at"),
            "last_error": None if cfg.get("adapter_type") in PULL else
            "minipeek has no public webhook URL; webhook adapters receive events on Mixpeek Cloud",
            "webhook_url": cfg.get("webhook_url")}


def refresh(svc, ns, bucket: str) -> dict:
    b, cfg = _cfg(svc, ns, bucket)
    kind = cfg.get("adapter_type")
    if kind not in PULL:
        raise AdapterError(f"refresh copies a pull source (collection or bucket); a {kind} adapter takes webhooks")
    if cfg.get("enabled") is False:
        raise AdapterError("the source adapter is disabled")
    st = _state(ns, b["bucket_id"])
    done = set(st.get("copied") or [])
    bodies, keys, skipped = [], [], 0
    if kind == "collection":
        c = svc._get(ns, "collections", cfg.get("source_collection_id") or "")
        f = coerce_filters(cfg.get("source_filters"))
        src = [d for d in ns.rows("collections", c["collection_id"]) if matches(d, f)]
        for d in src:
            if d["document_id"] in done:
                skipped += 1
                continue
            lin = (d.get("_internal") or {}).get("lineage") or {}
            bodies.append({**{k: v for k, v in d.items() if k not in SKIP}, "source_details": [{
                "source_document_id": d["document_id"], "source_collection_id": c["collection_id"],
                "root_bucket_id": lin.get("root_bucket_id"),
                "upstream_lineage_chain": [*(lin.get("chain") or []), {"collection_id": c["collection_id"]}]}]})
            keys.append(d["document_id"])
    else:
        per = {}
        src = []
        for sb in cfg.get("source_bucket_ids") or []:
            bb = svc._get(ns, "buckets", sb)
            rows = ns.rows("buckets", bb["bucket_id"])
            src += rows
            n = 0
            for r in rows:
                if r["object_id"] in done:
                    skipped += 1
                    continue
                bodies.append({**{k: v for k, v in r.items() if k not in SKIP},
                               "blobs": r.get("blobs") or [], "metadata": r.get("metadata") or {}})
                keys.append(r["object_id"])
                n += 1
            per[bb["bucket_id"]] = {"objects": len(rows), "fanned": n}
    made = svc.create_objects(ns, b["bucket_id"], bodies) if bodies else []
    batch_ids, errors = [], []
    if made:
        try:
            bt = svc.create_batch(ns, b["bucket_id"], {"object_ids": [o["object_id"] for o in made], "auto_submit": True})
            batch_ids.append(bt["batch_id"])
        except Exception as e:  # noqa: BLE001 - reported, as Cloud reports batch_errors
            errors.append(str(e)[:300])
    st["copied"] = sorted(done | set(keys))
    st.setdefault("runs", []).append((time.time(), len(made)))
    st["last_flush_at"] = time.time()
    _save_state(ns, b["bucket_id"], st)
    if kind == "collection":
        return {"bucket_id": b["bucket_id"], "status": "refreshed", "source_collection_id": c["collection_id"],
                "total_source_documents": len(src), "demoted": len(made), "skipped_already_demoted": skipped,
                "batch_ids": batch_ids, "batch_errors": errors}
    return {"bucket_id": b["bucket_id"], "status": "refreshed", "source_bucket_ids": list(per),
            "total_source_objects": len(src), "fanned": len(made), "skipped_already_fanned": skipped,
            "batch_ids": batch_ids, "batch_errors": errors, "per_source": per}
