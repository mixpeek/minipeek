"""Bucket syncs, on Mixpeek's routes and models (/v1/buckets/{bucket_id}/syncs..., SyncConfigurationModel,
SyncJobModel, SyncMetricsResponse): a sync reads a storage connection's files (connections.py) into the bucket.

    create, list, get, patch, delete      the configuration, with Cloud's defaults
    trigger                               answers {sync_job_id, sync_config_id, status, triggered_at} at once and
                                          runs in the background, as Cloud does; a paused sync is refused (409)
                                          and a running one answers queued_follow_up: one more run follows it
    jobs, jobs/{id}, metrics              the runs, one run's progress, and the configuration's counters
    pause, resume, unlock                 the run state
    dlq, dlq/requeue, dlq/bulk-mark-failed  the files a run could not take, with the reason, and their retry

A run lists the source under source_path, keeps the files file_filters admits (up to max_objects_per_run), and
for each file: a file already synced with the same ETag is skipped (skip_duplicates); a new one becomes an object;
a changed one updates its object in place (reconcile.on_update, default on). schema_mapping decides the object's
blobs and fields (file, constant, filename_regex, folder_path, metadata and tag sources); with no mapping the file
goes to the bucket's first blob property. Then the new and changed objects are submitted as one batch, unless
skip_batch_submission. A file that fails goes to the dead-letter queue with its error.

An http_api connection (http_api.py) reads the JSON API at source_path instead: each item is keyed by its
item_id_field, an item whose item_modified_field is not newer than the last completed run is skipped (an item that
never landed is taken whatever its time), and an item whose body hash is unchanged is skipped. With no schema_mapping
the item's JSON goes to the bucket's "content" blob property (else its first blob property), as Mixpeek's default
maps the file to content; a mapping reads the item's top-level fields as metadata sources keyed http_api_<field>.
"""
from __future__ import annotations

import json
import re
import secrets
import threading
import time
from datetime import datetime, timezone

from . import connections as cx
from . import http_api

BLOB_TYPES = ("image", "video", "audio", "text", "pdf", "document", "file")
_RUNNING: dict[str, threading.Thread] = {}
_FOLLOW: set[str] = set()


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
    if conn["provider_type"] == "http_api" and not str(body.get("source_path") or "").strip().startswith(("http://", "https://")):
        raise SyncError("source_path is required for an http_api connection: the API URL, http:// or https://")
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


PRIVATE = ("dlq", "sync_checkpoints", "http_api_modified_since")


def public(s: dict) -> dict:
    return {k: v for k, v in s.items() if k not in PRIVATE} | {"sync_checkpoints": {}}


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

def trigger(svc, ns, bucket: str, sync_id: str, by: str = "manual") -> dict:
    s = _get(ns, svc._get(ns, "buckets", bucket)["bucket_id"], sync_id)
    if s.get("paused"):
        raise SyncError(f"Sync configuration '{sync_id}' is paused. Resume it, then trigger again.", 409)
    now = _now()
    t = _RUNNING.get(sync_id)
    if s.get("locked") and t is not None and t.is_alive():
        # a change reported during a run may be past its listing: one more run follows it, however many triggers came
        _FOLLOW.add(sync_id)
        return {"sync_job_id": s.get("current_sync_run_id"), "sync_config_id": sync_id,
                "status": "queued_follow_up", "triggered_at": now}
    job = {"sync_job_id": f"sjob_{secrets.token_hex(6)}", "sync_config_id": sync_id, "internal_id": "local",
           "namespace_id": ns.id, "status": "running", "trigger": by, "phase": "listing", "total_files": None,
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


_TRANSFORMS = {"lowercase": str.lower, "uppercase": str.upper, "trim": str.strip}


def _transform(val, name):
    if not name or not isinstance(val, str):
        return val
    if name == "json_parse":
        try:
            return json.loads(val)
        except ValueError:
            return val
    return _TRANSFORMS.get(name, lambda v: v)(val)


def _mapped_http(svc, b: dict, s: dict, conn: dict, f: dict, path: str) -> dict:
    """The object body for an http_api item, as Mixpeek's SchemaMappingApplicator maps a FileInfo."""
    types = svc._schema_types(b)
    blob_props = [k for k, t in types.items() if t in BLOB_TYPES]
    default = "content" if types.get("content") in BLOB_TYPES else (blob_props[0] if blob_props else None)
    maps = ((s.get("schema_mapping") or {}).get("mappings")) or (
        {default: {"target_type": "blob", "source": {"type": "file"}}} if default else {})
    if not maps:
        raise SyncError("the bucket has no blob property and the sync no schema_mapping")
    body: dict = {"blobs": [], "metadata": {"provider": "http_api", "connection_id": conn["connection_id"],
                                             "source": "storage_sync", "mime_type": f["mime_type"],
                                             "original_path": f["path"], "source_object_id": f["file_id"],
                                             **f["metadata"]}}
    for target, m in maps.items():
        src = m.get("source") or {}
        st = src.get("type")
        if st == "file":
            val = path if m.get("target_type") == "blob" else None
        elif st == "constant":
            val = src.get("value")
        elif st == "filename_regex":
            mm = re.search(src["pattern"], f["name"])
            val = mm.group(1) if mm and mm.groups() else src.get("default")
        elif st == "folder_path":
            segs = [x for x in f["path"].split("/")[:-1] if x]
            seg = src.get("segment")
            if src.get("full_path"):
                val = "/".join(f["path"].split("/")[:-1])
            elif not segs:
                val = None
            elif seg is None:
                val = segs[-1]
            else:
                val = segs[seg] if -len(segs) <= seg < len(segs) else None
        elif st == "metadata":
            k = src.get("key") or ""
            val = f["metadata"].get(k.lower()) or f["metadata"].get(k)
            if val is None:
                val = f.get(k)  # the item's own fields, by their full key: http_api_<field>
        elif st == "tag":
            val = None  # an API item has no tags
        else:
            raise SyncError(f"mapping source {st!r} reads another provider; an http_api sync maps file, constant, "
                            "filename_regex, folder_path and metadata (http_api_<field>)")
        val = _transform(val, m.get("transform")) if m.get("target_type") != "blob" else val
        if m.get("target_type") == "blob":
            if val is not None:
                body["blobs"].append({"property": m.get("blob_property") or target, "key_prefix": f"/{f['name']}",
                                      "type": m.get("blob_type") if m.get("blob_type") not in (None, "auto")
                                      else types.get(m.get("blob_property") or target), "data": val})
        elif val is not None:
            body[target] = val
        elif m.get("required"):
            raise SyncError(f"Required field '{target}' could not be extracted")
    return body


def _listing(svc, s: dict, conn: dict, cps: dict, objs: dict) -> list[dict]:
    """The run's entries, one per file or item: ref (checkpoint and DLQ key), token (what a change changes),
    size, data() and body(path)."""
    if conn["provider_type"] == "http_api":
        since = s.get("http_api_modified_since") or (s.get("file_filters") or {}).get("modified_after")
        since_dt = http_api.parse_timestamp(since) if since else None

        def keep(fid):  # never landed: taken whatever its modified time
            cp = cps.get(fid)
            return not cp or cp.get("object_id") not in objs

        pv = http_api.Provider(conn["provider_config"])
        out = []
        for f in pv.iter_objects(s["source_path"], since_dt, keep):
            content = f.pop("content")
            out.append({"ref": f["file_id"], "token": f["metadata"][http_api.ITEM_HASH_KEY], "size": f["size"],
                        "data": (lambda c=content: c), "suffix": ".json",
                        "body": (lambda bk, path, f=f: _mapped_http(svc, bk, s, conn, f, path))})
        return out
    out = []
    for f in cx.list_files(conn, s["source_path"]):
        if not cx.matches(f, s.get("file_filters")):
            continue
        k = f["key"]
        out.append({"ref": f"s3://{f['bucket']}/{k}", "token": f["etag"], "size": f["size"],
                    "data": (lambda f=f: cx.fetch(conn, f["bucket"], f["key"])),
                    "suffix": "." + k.rsplit(".", 1)[-1][:8] if "." in k else "",
                    "body": (lambda bk, path, f=f: _mapped(svc, bk, s, conn, f, path))})
    return out


def _drop_gone(svc, ns, b: dict, cps: dict, objs: dict, seen: set[str]) -> int:
    """reconcile.on_delete: an object whose file left the source goes, with its documents. The whole listing is compared,
    before max_objects_per_run cuts it, so a file past the cut is never mistaken for a deleted one."""
    from . import object_ops

    gone = [ref for ref in cps if ref not in seen]
    for ref in gone:
        oid = cps.pop(ref).get("object_id")
        if oid in objs:
            object_ops.delete(svc, ns, b["bucket_id"], oid)
            objs.pop(oid)
    return len(gone)


def tick(svc, now: float | None = None) -> list[str]:
    """Start every continuous sync whose polling interval has passed; the ids started. Events make a sync prompt; the
    poll is what finds a file whose event never came."""
    now = time.time() if now is None else now
    started = []
    for ns in svc.store.namespaces():
        for s in ns.list("syncs"):
            if s.get("sync_mode") != "continuous" or s.get("paused") or not s.get("is_active", True):
                continue
            last = s.get("last_sync_at") or s["created_at"]
            t = _RUNNING.get(s["sync_config_id"])
            if (t is None or not t.is_alive()) and now - datetime.fromisoformat(last).timestamp() >= s["polling_interval_seconds"]:
                trigger(svc, ns, s["bucket_id"], s["sync_config_id"], by="schedule")
                started.append(s["sync_config_id"])
    return started


def start_poller(svc, every: float = 5.0) -> threading.Thread:
    """Run tick() every few seconds beside the server (cli: up and serve)."""
    def loop():
        while True:
            try:
                tick(svc)
            except Exception as e:  # noqa: BLE001 - one bad sync must not stop the others' polls
                print(f"minipeek: sync poll failed: {type(e).__name__}: {e}", flush=True)
            time.sleep(every)

    th = threading.Thread(target=loop, name="sync-poller", daemon=True)
    th.start()
    return th


def _run(svc, ns, sync_id: str, job_id: str) -> None:
    from . import media

    s = ns.get("syncs", sync_id)
    job = ns.get("sync_jobs", job_id)
    b = ns.get("buckets", s["bucket_id"])
    t0 = time.time()
    new_ids: list[str] = []
    try:
        conn = cx.get_raw(svc.store, s["connection_id"])
        cps = s.setdefault("sync_checkpoints", {})
        objs = {o["object_id"]: o for o in ns.rows("buckets", b["bucket_id"])}
        listed = _listing(svc, s, conn, cps, objs)
        if (s.get("reconcile") or {}).get("on_delete") and conn["provider_type"] != "http_api":
            job["files_deleted"] = _drop_gone(svc, ns, b, cps, objs, {e["ref"] for e in listed})
        listed = listed[: s.get("max_objects_per_run") or 100000]
        job.update({"total_files": len(listed), "phase": "syncing"})
        ns.put("sync_jobs", job)
        for i, e in enumerate(listed):
            ref = e["ref"]
            cp = cps.get(ref)
            try:
                if cp and cp.get("etag") == e["token"] and s.get("skip_duplicates", True) and cp.get("object_id") in objs:
                    continue
                path = str(media.keep_bytes(e["data"](), e["suffix"]))
                body = e["body"](b, path)
                if cp and cp.get("object_id") in objs:
                    if not (s.get("reconcile") or {}).get("on_update", True):
                        continue
                    o = {**svc._object(b, body), "object_id": cp["object_id"], "created_at": objs[cp["object_id"]].get("created_at")}
                    ns.upsert_rows("buckets", b["bucket_id"], [o], "object_id")
                else:
                    o = svc.create_objects(ns, b["bucket_id"], [body])[0]
                cps[ref] = {"etag": e["token"], "object_id": o["object_id"]}
                new_ids.append(o["object_id"])
                job["files_synced"] += 1
                s["total_bytes_synced"] = s.get("total_bytes_synced", 0) + e["size"]
            except Exception as ex:  # noqa: BLE001 - one file's failure goes to the dead-letter queue
                job["files_failed"] += 1
                s.setdefault("dlq", []).append({"dlq_id": f"dlq_{secrets.token_hex(5)}", "file_path": ref,
                                                 "error_type": type(ex).__name__, "error_message": str(ex)[:500],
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
        if conn["provider_type"] == "http_api":
            # the next run's modified_since: this run's start, so an item changed while it ran is taken next time
            s["http_api_modified_since"] = job["started_at"]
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
        if sync_id in _FOLLOW:
            _FOLLOW.discard(sync_id)
            if not s.get("paused"):
                trigger(svc, ns, s["bucket_id"], sync_id, by="queued_follow_up")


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
