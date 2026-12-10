"""Bucket syncs, on Mixpeek's routes and models (/v1/buckets/{bucket_id}/syncs..., SyncConfigurationModel,
SyncJobModel, SyncMetricsResponse): a sync reads a storage connection's files (connections.py) into the bucket.

    create, list, get, patch, delete      the configuration, with Cloud's defaults
    trigger                               answers {sync_job_id, sync_config_id, status, triggered_at} at once and
                                          runs in the background, as Cloud does; a paused sync is refused (409)
                                          and a running one answers skipped_already_running
    jobs, jobs/{id}, metrics              the runs, one run's progress, and the configuration's counters
    pause, resume, unlock                 the run state
    dlq, dlq/requeue, dlq/bulk-mark-failed  the files a run could not take, with the reason, and their retry

A run lists the source under source_path, keeps the files file_filters admits (up to max_objects_per_run), and
for each file: a file already synced with the same ETag is skipped (skip_duplicates); a new one becomes an object;
a changed one updates its object in place (reconcile.on_update, default on). schema_mapping decides the object's
blobs and fields (file, constant, filename_regex, folder_path, metadata and tag sources); with no mapping the file
goes to the bucket's first blob property. Then the new and changed objects are submitted as one batch, unless
skip_batch_submission. A file that fails goes to the dead-letter queue with its error.
"""
from __future__ import annotations

import re
import secrets
import threading
import time
from datetime import datetime, timezone

from . import connections as cx

BLOB_TYPES = ("image", "video", "audio", "text", "pdf", "document", "file")
_RUNNING: dict[str, threading.Thread] = {}


class SyncError(ValueError):
    def __init__(self, msg: str, status: int = 422):
        super().__init__(msg)
        self.status = status


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get(ns, bucket_id: str, sync_id: str) -> dict:
    s = ns.find("syncs", sync_id)
    if s is None or s["bucket_id"] != bucket_id:
        raise SyncError(f"Sync configuration '{sync_id}' not found in bucket '{bucket_id}'", 404)
    return s


def create(svc, ns, bucket: str, body: dict) -> dict:
    b = svc._get(ns, "buckets", bucket)
    if not body.get("connection_id"):
        raise SyncError("connection_id is required")
    conn = cx.get_raw(svc.store, body["connection_id"])
    mode = body.get("sync_mode") or "continuous"
    if mode not in ("initial_only", "continuous"):
        raise SyncError("sync_mode is initial_only or continuous")
    now = _now()
    rec = {"sync_config_id": f"sync_{secrets.token_hex(6)}", "sync_name": None, "bucket_id": b["bucket_id"],
           "connection_id": conn["connection_id"], "internal_id": "local", "namespace_id": ns.id,
           "source_path": body.get("source_path") or "", "file_filters": body.get("file_filters"),
           "schema_mapping": body.get("schema_mapping"), "sync_mode": mode,
           "polling_interval_seconds": int(body.get("polling_interval_seconds") or 300),
           "batch_size": int(body.get("batch_size") or 50), "create_object_on_confirm": True,
           "skip_duplicates": body.get("skip_duplicates", True) is not False,
           "skip_batch_submission": bool(body.get("skip_batch_submission")),
           "batch_collection_ids": body.get("batch_collection_ids"), "ingest_filter": body.get("ingest_filter"),
           "reconcile": {"on_delete": False, "on_update": True, "on_filter_drift": False, "re_extract_on_update": True,
                         "re_extract_fields": None, **(body.get("reconcile") or {})},
           "status": "ACTIVE", "is_active": True, "total_files_discovered": 0, "total_files_synced": 0,
           "total_files_failed": 0, "total_bytes_synced": 0, "stats": None, "created_at": now, "updated_at": now,
           "last_sync_at": None, "per_shard_last_sync_at": {}, "next_sync_at": None, "created_by_user_id": "local",
           "last_error": None, "consecutive_failures": 0, "provider_filters": body.get("provider_filters") or {},
           "source_type": conn["provider_type"], "metadata": body.get("metadata") or {}, "locked_by_worker_id": None,
           "locked_at": None, "lock_expires_at": None, "pending_incremental_sync": False, "pending_full_sync": False,
           "paused": False, "pause_reason": None, "paused_at": None, "paused_by_user_id": None,
           "description": body.get("description"), "max_objects_per_run": int(body.get("max_objects_per_run") or 100000),
           "max_batch_chunk_size": 1000, "batch_chunk_size": 100, "sync_concurrency": body.get("sync_concurrency"),
           "current_sync_run_id": None, "sync_run_counter": 0, "batch_ids": [], "task_ids": [], "batches_created": 0,
           "resume_enabled": True, "resume_cursor": None, "resume_last_primary_key": None, "resume_objects_processed": 0,
           "resume_checkpoint_frequency": 1000, "current_cursor": None, "sync_checkpoints": {}, "schedule": None,
           "sync_progress": {}, "locked": False, "dlq": []}
    ns.put("syncs", rec)
    return public(rec)


def public(s: dict) -> dict:
    return {k: v for k, v in s.items() if k not in ("dlq", "sync_checkpoints")} | {"sync_checkpoints": {}}


def list_(svc, ns, bucket: str, body: dict | None = None, limit: int = 20, offset: int = 0) -> dict:
    b = svc._get(ns, "buckets", bucket)
    body = body or {}
    rows = [s for s in ns.list("syncs") if s["bucket_id"] == b["bucket_id"]
            and (not body.get("connection_id") or s["connection_id"] == body["connection_id"])
            and (body.get("is_active") is None or s["is_active"] == body["is_active"])
            and (not body.get("status") or s["status"] == body["status"])]
    rows.sort(key=lambda s: s["created_at"], reverse=True)
    page = rows[offset: offset + limit]
    return {"results": [public(s) for s in page], "total": len(rows),
            "pagination": {"total": len(rows), "page": offset // max(limit, 1) + 1, "page_size": limit,
                           "total_pages": -(-len(rows) // max(limit, 1)), "next_page": None, "previous_page": None}}


def get(svc, ns, bucket: str, sync_id: str) -> dict:
    return public(_get(ns, svc._get(ns, "buckets", bucket)["bucket_id"], sync_id))


PATCHABLE = ("file_filters", "description", "metadata", "status", "is_active", "polling_interval_seconds", "batch_size",
             "schema_mapping", "skip_batch_submission", "batch_collection_ids", "ingest_filter", "max_objects_per_run",
             "sync_concurrency", "reconcile", "provider_filters")


def patch(svc, ns, bucket: str, sync_id: str, body: dict) -> dict:
    s = _get(ns, svc._get(ns, "buckets", bucket)["bucket_id"], sync_id)
    unknown = set(body or {}) - set(PATCHABLE)
    if unknown:
        raise SyncError(f"these fields can't be changed: {sorted(unknown)}")
    s.update(body or {})
    s["updated_at"] = _now()
    ns.put("syncs", s)
    return public(s)


def delete(svc, ns, bucket: str, sync_id: str) -> dict:
    s = _get(ns, svc._get(ns, "buckets", bucket)["bucket_id"], sync_id)
    ns.delete("syncs", s["sync_config_id"])
    return {"message": f"Sync configuration {sync_id} deleted"}


def set_paused(svc, ns, bucket: str, sync_id: str, paused: bool) -> dict:
    s = _get(ns, svc._get(ns, "buckets", bucket)["bucket_id"], sync_id)
    s.update({"paused": paused, "pause_reason": None, "paused_at": _now() if paused else None,
              "paused_by_user_id": "local" if paused else None, "updated_at": _now()})
    ns.put("syncs", s)
    return public(s)


def unlock(svc, ns, bucket: str, sync_id: str) -> dict:
    s = _get(ns, svc._get(ns, "buckets", bucket)["bucket_id"], sync_id)
    if not s.get("locked"):
        return {"status": "no_lock", "message": "No lock is currently held"}
    prev = {"locked_by_worker_id": s.get("locked_by_worker_id"), "locked_at": s.get("locked_at")}
    s.update({"locked": False, "locked_by_worker_id": None, "locked_at": None, "lock_expires_at": None})
    ns.put("syncs", s)
    return {"status": "unlocked", "previous_lock": prev}


# ---- a run ---------------------------------------------------------------------------------------------------

def trigger(svc, ns, bucket: str, sync_id: str) -> dict:
    s = _get(ns, svc._get(ns, "buckets", bucket)["bucket_id"], sync_id)
    if s.get("paused"):
        raise SyncError(f"Sync configuration '{sync_id}' is paused. Resume it, then trigger again.", 409)
    now = _now()
    t = _RUNNING.get(sync_id)
    if s.get("locked") and t is not None and t.is_alive():
        return {"sync_job_id": s.get("current_sync_run_id"), "sync_config_id": sync_id,
                "status": "skipped_already_running", "triggered_at": now}
    job = {"sync_job_id": f"sjob_{secrets.token_hex(6)}", "sync_config_id": sync_id, "internal_id": "local",
           "namespace_id": ns.id, "status": "running", "trigger": "manual", "phase": "listing", "total_files": None,
           "files_synced": 0, "files_failed": 0, "files_verified": None, "started_at": now, "completed_at": None,
           "updated_at": now, "error": None, "resumed_via": None, "metadata": {}, "progress_percent": 0.0,
           "throughput_files_per_min": None, "lag_seconds": None, "current_cursor": None, "progress": {}}
    ns.put("sync_jobs", job)
    s.update({"locked": True, "locked_by_worker_id": "minipeek", "locked_at": now, "current_sync_run_id": job["sync_job_id"],
              "sync_run_counter": s.get("sync_run_counter", 0) + 1})
    ns.put("syncs", s)
    th = threading.Thread(target=_run, args=(svc, ns, s["sync_config_id"], job["sync_job_id"]), daemon=True)
    _RUNNING[sync_id] = th
    th.start()
    return {"sync_job_id": job["sync_job_id"], "sync_config_id": sync_id, "status": "running", "triggered_at": now}


def _mapped(svc, b: dict, s: dict, conn: dict, f: dict, path: str) -> dict:
    """The object body for a file, from schema_mapping (or the bucket's first blob property)."""
    types = svc._schema_types(b)
    blob_props = [k for k, t in types.items() if t in BLOB_TYPES]
    maps = ((s.get("schema_mapping") or {}).get("mappings")) or (
        {blob_props[0]: {"target_type": "blob", "source": {"type": "file"}}} if blob_props else {})
    if not maps:
        raise SyncError("the bucket has no blob property and the sync no schema_mapping")
    key = f["key"]
    body: dict = {"blobs": [], "metadata": {"source_url": f"s3://{f['bucket']}/{key}", "etag": f["etag"],
                                             "size_bytes": f["size"]}}
    meta = None
    for target, m in maps.items():
        src = m.get("source") or {}
        st = src.get("type")
        if st == "file":
            val = path
        elif st == "constant":
            val = src.get("value")
        elif st == "filename_regex":
            mm = re.search(src["pattern"], key.rsplit("/", 1)[-1])
            val = (mm.group(1) if mm and mm.groups() else mm.group(0)) if mm else src.get("default")
        elif st == "folder_path":
            parts = key.split("/")[:-1]
            seg = src.get("segment")
            val = "/".join(parts) if src.get("full_path") or seg is None else (parts[seg] if -len(parts) <= seg < len(parts) else None)
        elif st in ("metadata", "tag"):
            if meta is None:
                cl = cx.client(conn)
                meta = {"metadata": cl.head_object(Bucket=f["bucket"], Key=key).get("Metadata") or {},
                        "tag": {t["Key"]: t["Value"] for t in cl.get_object_tagging(Bucket=f["bucket"], Key=key).get("TagSet") or []}}
            val = meta[st].get(src["key"])
        else:
            raise SyncError(f"mapping source {st!r} reads another provider; minipeek maps file, constant, "
                            "filename_regex, folder_path, metadata and tag")
        if m.get("target_type") == "blob":
            body["blobs"].append({"property": m.get("blob_property") or target,
                                  "type": m.get("blob_type") or types.get(target), "data": val})
        elif val is not None:
            body[target] = val
        elif m.get("required"):
            raise SyncError(f"required field {target!r} has no value for {key}")
    return body


def _run(svc, ns, sync_id: str, job_id: str) -> None:
    from . import media

    s = ns.get("syncs", sync_id)
    job = ns.get("sync_jobs", job_id)
    b = ns.get("buckets", s["bucket_id"])
    t0 = time.time()
    new_ids: list[str] = []
    try:
        conn = cx.get_raw(svc.store, s["connection_id"])
        listed = [f for f in cx.list_files(conn, s["source_path"]) if cx.matches(f, s.get("file_filters"))]
        listed = listed[: s.get("max_objects_per_run") or 100000]
        job.update({"total_files": len(listed), "phase": "syncing"})
        ns.put("sync_jobs", job)
        cps = s.setdefault("sync_checkpoints", {})
        objs = {o["object_id"]: o for o in ns.rows("buckets", b["bucket_id"])}
        for i, f in enumerate(listed):
            ref = f"s3://{f['bucket']}/{f['key']}"
            cp = cps.get(ref)
            try:
                if cp and cp.get("etag") == f["etag"] and s.get("skip_duplicates", True) and cp.get("object_id") in objs:
                    continue
                data = cx.fetch(conn, f["bucket"], f["key"])
                path = str(media.keep_bytes(data, "." + f["key"].rsplit(".", 1)[-1][:8] if "." in f["key"] else ""))
                body = _mapped(svc, b, s, conn, f, path)
                if cp and cp.get("object_id") in objs:
                    if not (s.get("reconcile") or {}).get("on_update", True):
                        continue
                    o = {**svc._object(b, body), "object_id": cp["object_id"], "created_at": objs[cp["object_id"]].get("created_at")}
                    ns.upsert_rows("buckets", b["bucket_id"], [o], "object_id")
                else:
                    o = svc.create_objects(ns, b["bucket_id"], [body])[0]
                cps[ref] = {"etag": f["etag"], "object_id": o["object_id"]}
                new_ids.append(o["object_id"])
                job["files_synced"] += 1
                s["total_bytes_synced"] = s.get("total_bytes_synced", 0) + f["size"]
            except Exception as e:  # noqa: BLE001 - one file's failure goes to the dead-letter queue
                job["files_failed"] += 1
                s.setdefault("dlq", []).append({"dlq_id": f"dlq_{secrets.token_hex(5)}", "file_path": ref,
                                                 "error_type": type(e).__name__, "error_message": str(e)[:500],
                                                 "retry_count": 0, "status": "pending", "created_at": _now()})
            job["progress_percent"] = round(100.0 * (i + 1) / max(len(listed), 1), 1)
        if new_ids and not s.get("skip_batch_submission"):
            job["phase"] = "submitting"
            bt = svc.create_batch(ns, b["bucket_id"], {"object_ids": new_ids, "auto_submit": True,
                                                       **({"collection_ids": s["batch_collection_ids"]} if s.get("batch_collection_ids") else {})})
            s["batch_ids"] = [*s.get("batch_ids", []), bt["batch_id"]]
            s["batches_created"] = s.get("batches_created", 0) + 1
        s.update({"total_files_discovered": len(listed), "total_files_synced": s.get("total_files_synced", 0) + job["files_synced"],
                  "total_files_failed": s.get("total_files_failed", 0) + job["files_failed"], "last_error": None,
                  "consecutive_failures": 0})
        job.update({"status": "completed", "phase": "done"})
    except Exception as e:  # noqa: BLE001 - the run's failure is the job's answer
        s.update({"last_error": f"{type(e).__name__}: {str(e)[:300]}", "consecutive_failures": s.get("consecutive_failures", 0) + 1})
        job.update({"status": "failed", "error": s["last_error"]})
    finally:
        now = _now()
        mins = max(time.time() - t0, 1e-6) / 60
        job.update({"completed_at": now, "updated_at": now, "throughput_files_per_min": round(job["files_synced"] / mins, 2)})
        s.update({"locked": False, "locked_by_worker_id": None, "locked_at": None, "last_sync_at": now, "updated_at": now,
                  "last_job_id": job_id})
        ns.put("sync_jobs", job)
        ns.put("syncs", s)


def jobs(svc, ns, bucket: str, sync_id: str, body: dict | None = None, limit: int = 20, offset: int = 0) -> dict:
    _get(ns, svc._get(ns, "buckets", bucket)["bucket_id"], sync_id)
    rows = [j for j in ns.list("sync_jobs") if j["sync_config_id"] == sync_id
            and (not (body or {}).get("status") or j["status"] == body["status"])]
    rows.sort(key=lambda j: j["started_at"] or "", reverse=True)
    page = rows[offset: offset + limit]
    return {"results": page, "total": len(rows),
            "pagination": {"total": len(rows), "page": offset // max(limit, 1) + 1, "page_size": limit,
                           "total_pages": -(-len(rows) // max(limit, 1)), "next_page": None, "previous_page": None}}


def job(svc, ns, bucket: str, sync_id: str, job_id: str) -> dict:
    _get(ns, svc._get(ns, "buckets", bucket)["bucket_id"], sync_id)
    j = ns.find("sync_jobs", job_id)
    if j is None or j["sync_config_id"] != sync_id:
        raise SyncError(f"Sync job '{job_id}' not found", 404)
    return j


def metrics(svc, ns, bucket: str, sync_id: str) -> dict:
    s = _get(ns, svc._get(ns, "buckets", bucket)["bucket_id"], sync_id)
    last = ns.find("sync_jobs", s["last_job_id"]) if s.get("last_job_id") else None
    since = None
    if s.get("last_sync_at"):
        since = int((datetime.now(timezone.utc) - datetime.fromisoformat(s["last_sync_at"])).total_seconds())
    seen = s.get("total_files_synced", 0) + s.get("total_files_failed", 0)
    by: dict[str, int] = {}
    for d in s.get("dlq") or []:
        if d["status"] == "pending":
            by[d["error_type"]] = by.get(d["error_type"], 0) + 1
    stale_after = 2 * s["polling_interval_seconds"] if s["sync_mode"] == "continuous" else None
    t = _RUNNING.get(sync_id)
    return {"sync_config_id": sync_id, "status": s["status"], "is_active": s["is_active"], "paused": s["paused"],
            "total_files_discovered": s["total_files_discovered"], "total_files_synced": s["total_files_synced"],
            "total_files_failed": s["total_files_failed"], "batches_created": s["batches_created"],
            "sync_run_counter": s["sync_run_counter"], "consecutive_failures": s["consecutive_failures"],
            "last_error": s["last_error"], "last_sync_at": s["last_sync_at"], "next_sync_at": s["next_sync_at"],
            "seconds_since_last_sync": since,
            "is_stale": bool(stale_after and since is not None and since > stale_after),
            "intervals_since_last_sync": round(since / s["polling_interval_seconds"], 2) if since is not None else None,
            "stale_after_seconds": stale_after, "failure_rate": round(s["total_files_failed"] / seen, 4) if seen else 0.0,
            "healthy": s["consecutive_failures"] == 0, "dlq_total": sum(by.values()), "dlq_by_error": by,
            "running_job": bool(t is not None and t.is_alive()), "stalled": False, "stalled_reason": None,
            "last_job": last}


def dlq(svc, ns, bucket: str, sync_id: str, body: dict | None = None) -> dict:
    s = _get(ns, svc._get(ns, "buckets", bucket)["bucket_id"], sync_id)
    types = (body or {}).get("error_types")
    rows = [d for d in s.get("dlq") or [] if d["status"] == "pending" and (not types or d["error_type"] in types)]
    return {"results": rows, "total": len(rows)}


def requeue(svc, ns, bucket: str, sync_id: str, body: dict | None = None) -> dict:
    """Pending entries are dropped from the queue and their files forgotten, so the next run takes them again."""
    s = _get(ns, svc._get(ns, "buckets", bucket)["bucket_id"], sync_id)
    types = (body or {}).get("error_types")
    n = 0
    for d in s.get("dlq") or []:
        if d["status"] == "pending" and (not types or d["error_type"] in types):
            d["status"], d["retry_count"] = "requeued", d["retry_count"] + 1
            s.get("sync_checkpoints", {}).pop(d["file_path"], None)
            n += 1
    ns.put("syncs", s)
    return {"requeued": n}


def mark_failed(svc, ns, bucket: str, sync_id: str, body: dict) -> dict:
    s = _get(ns, svc._get(ns, "buckets", bucket)["bucket_id"], sync_id)
    types = (body or {}).get("error_types")
    if not types:
        raise SyncError("error_types is required")
    n = 0
    for d in s.get("dlq") or []:
        if d["status"] == "pending" and d["error_type"] in types:
            d["status"] = "failed"
            n += 1
    ns.put("syncs", s)
    return {"updated": n}
