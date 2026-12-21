"""Mixpeek's upload flow, on this machine: create an upload, PUT the file, confirm.

On Mixpeek, POST /v1/buckets/{b}/uploads returns a presigned S3 URL; the client PUTs the file there and then confirms,
which creates the bucket object and can submit its batch. Here the "presigned" URL is this server's own
PUT /minipeek/uploads/{b}/{id}/content, the file lands under the namespace's directory (its record is a row of the
namespace's state table), and confirm does the rest
in the same process. The request and response fields are Mixpeek's (`CreateUploadRequest`, `UploadResponse`,
`ConfirmUploadRequest`, `ConfirmUploadResponse`), so a client written for one works on the other.
"""

from __future__ import annotations

import hashlib
import mimetypes
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .service import ApiError
from .store import Namespace

MEDIA = ("video", "image", "audio")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dir(ns: Namespace, upload_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", upload_id or ""):
        raise ApiError(422, f"upload id '{upload_id}' is not valid")
    return Path(ns.dir) / "uploads" / upload_id


def _load(ns: Namespace, upload_id: str) -> dict:
    """The upload's record, a row upload:<id> of the namespace's state table. Its file is under the namespace's
    directory, uploads/<id>/<filename>."""
    _dir(ns, upload_id)  # refuses an id that is not one
    rec = ns.table.get(f"upload:{upload_id}")
    if rec is None:
        raise ApiError(404, f"upload '{upload_id}' not found")
    return dict(rec)


def _save(ns: Namespace, rec: dict) -> dict:
    _dir(ns, rec["upload_id"])
    ns.table.put({f"upload:{rec['upload_id']}": rec})
    return rec


def _kind(content_type: str, filename: str) -> str:
    ct = (content_type or mimetypes.guess_type(filename)[0] or "").lower()
    for k in MEDIA:
        if ct.startswith(k + "/"):
            return k
    return "text" if ct.startswith("text/") or ct in ("application/json", "application/csv") else ""


def _blob_property(bucket: dict, kind: str, wanted: str | None) -> str:
    props = (bucket.get("bucket_schema") or {}).get("properties") or {}
    if wanted:
        if wanted not in props:
            raise ApiError(422, f"bucket {bucket['bucket_name']} has no property '{wanted}'")
        return wanted
    for name, p in props.items():
        if isinstance(p, dict) and p.get("type") == kind:
            return name
    usable = [f"{n} ({p.get('type')})" for n, p in props.items() if isinstance(p, dict)
              and p.get("type") in (*MEDIA, "text")]
    raise ApiError(422, f"bucket {bucket['bucket_name']} has no {kind or 'matching'} property for this file; "
                        f"set blob_property to one of: {', '.join(usable) or 'none'}")


def create(svc, ns: Namespace, bucket_ident: str, body: dict, base_url: str) -> dict:
    b = svc._get(ns, "buckets", bucket_ident)
    filename = Path(body.get("filename") or "").name
    if not filename:
        raise ApiError(422, "filename is required")
    content_type = body.get("content_type") or mimetypes.guess_type(filename)[0] or "application/octet-stream"
    kind = body.get("blob_type") or _kind(content_type, filename)
    prop = _blob_property(b, kind, body.get("blob_property"))
    uid = f"upl_{secrets.token_hex(6)}"  # Mixpeek's upload ids carry the upl_ prefix too
    exp = int(body.get("presigned_url_expiration") or 3600)
    created = datetime.now(timezone.utc)
    rec = {"upload_id": uid, "bucket_id": b["bucket_id"], "filename": filename, "content_type": content_type,
           "file_size_bytes": body.get("file_size_bytes"),
           "presigned_url": f"{base_url.rstrip('/')}/minipeek/uploads/{b['bucket_id']}/{uid}/content"
                            f"?namespace={ns.record['namespace_id']}",
           "presigned_url_expiration": exp, "s3_key": f"uploads/{uid}/{filename}", "status": "PENDING",
           "metadata": body.get("metadata") or {}, "create_object_on_confirm": body.get("create_object_on_confirm", True),
           "object_metadata": body.get("object_metadata") or {}, "blob_property": prop,
           "blob_type": kind or (b.get("bucket_schema") or {}).get("properties", {}).get(prop, {}).get("type"),
           "file_hash": body.get("file_hash"), "skip_duplicates": bool(body.get("skip_duplicates", True)),
           "is_duplicate": False, "duplicate_of_upload_id": None, "skipped_unique_key": False, "existing_object_id": None,
           "message": None, "created_at": created.isoformat(),
           "expires_at": (created + timedelta(seconds=exp)).isoformat(), "completed_at": None, "verified_at": None,
           "etag": None, "object_id": None, "task_id": None}
    return _save(ns, rec)


def write(ns: Namespace, upload_id: str, data: bytes) -> dict:
    rec = _load(ns, upload_id)
    path = _dir(ns, upload_id) / rec["filename"]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    md5 = hashlib.md5(data).hexdigest()  # what the object store answers as the etag; Mixpeek keeps it as file_hash
    rec.update({"file_size_bytes": len(data), "status": "UPLOADED", "completed_at": _now(), "local_path": str(path),
                "etag": md5, "file_hash": rec.get("file_hash") or md5})
    _save(ns, rec)
    return {"upload_id": upload_id, "status": "UPLOADED", "file_size_bytes": len(data)}


def confirm(svc, ns: Namespace, bucket_ident: str, upload_id: str, body: dict) -> dict:
    """Create the object from the file and, with auto_submit_batch, extract it into every collection the bucket feeds.

    Required string properties the caller did not send (a bucket's unique key, an id field) take the file's name
    without its extension, so a template bucket with an `ad_id` or `video_id` takes a dropped file as it is.
    """
    b = svc._get(ns, "buckets", bucket_ident)
    rec = _load(ns, upload_id)
    if rec["bucket_id"] != b["bucket_id"]:
        raise ApiError(404, f"upload '{upload_id}' belongs to another bucket")
    if not rec.get("local_path"):
        raise ApiError(409, f"upload '{upload_id}' has no file yet: PUT it to presigned_url first")
    if rec.get("object_id"):
        return _confirmed(rec, "already confirmed")
    stem = Path(rec["filename"]).stem
    props = (b.get("bucket_schema") or {}).get("properties") or {}
    fields = dict(rec.get("object_metadata") or {})
    keys = set(((b.get("unique_key") or {}).get("fields")) or [])
    for name, p in props.items():
        if name != rec["blob_property"] and name not in fields and isinstance(p, dict) and p.get("type") == "string" \
                and (p.get("required") or name in keys):
            fields[name] = stem
    obj = svc.create_object(ns, b["bucket_id"], {"blobs": [{"property": rec["blob_property"], "type": rec["blob_type"],
                                                            "upload_id": upload_id}], **fields})
    oid, bid = obj["object_id"], b["bucket_id"]
    rec.update({"object_id": oid, "status": "COMPLETED", "verified_at": _now(), "etag": rec.get("etag") or body.get("etag"),
                "message": f"Object {oid} was created and is PENDING: nothing processes it yet. Create a batch with it "
                           f"(POST /v1/buckets/{bid}/batches) and submit that batch (POST /v1/buckets/{bid}/batches/"
                           "{batch_id}/submit), or confirm with auto_submit_batch=true to do both in this call."})
    if body.get("auto_submit_batch"):
        bt = svc.create_batch(ns, b["bucket_id"], {"object_ids": [oid], "auto_submit": True})
        rec.update({"task_id": bt.get("task_id"), "batch_id": bt["batch_id"],
                    "message": f"Object {oid} was created and batch {bt['batch_id']} processed it ({bt.get('status')})."})
    _save(ns, rec)
    return _confirmed(rec, rec["message"])


def _confirmed(rec: dict, message: str) -> dict:
    """Mixpeek's ConfirmUploadResponse."""
    return {"upload_id": rec["upload_id"], "status": rec["status"], "etag": rec.get("etag"),
            "file_size_bytes": rec.get("file_size_bytes"), "file_hash": rec.get("file_hash"),
            "verified_at": rec.get("verified_at"), "completed_at": rec.get("completed_at"),
            "object_id": rec.get("object_id"), "task_id": rec.get("task_id"), "batch_id": rec.get("batch_id"),
            "message": message}


def get(ns: Namespace, upload_id: str) -> dict:
    return _load(ns, upload_id)
