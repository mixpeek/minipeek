"""Storage connections, on Mixpeek's routes and models (/v1/organizations/connections, StorageConnectionModel):
create, list, get, patch, delete, test, folders and files. They are kept per store (one organization), beside the
namespaces, in connections.json.

minipeek reads the S3-compatible providers: s3, tigris and backblaze, with S3Config's access-key or role credentials,
region, endpoint_url (MinIO, R2, a local S3), bucket_name and verify_ssl; and http_api, a JSON API whose URL is
each sync's source_path (http_api.py, HTTPAPIConfig: checked on create and patch, its header values masked on read).
A connection of another provider is stored as sent, and testing or syncing it is refused by name: that provider runs
on Mixpeek Cloud.
"""
from __future__ import annotations

import fnmatch
import json
import os
import secrets
import threading
from datetime import datetime, timezone

from . import http_api

S3_LIKE = ("s3", "tigris", "backblaze")
_LOCK = threading.RLock()
_ROLES: dict[tuple, object] = {}  # (role_arn, external_id) -> a session that renews itself


class ConnectionError_(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _path(store):
    return store.root / "connections.json"


def _load(store) -> dict[str, dict]:
    p = _path(store)
    return json.loads(p.read_text()) if p.exists() else {}


def _save(store, rows: dict) -> None:
    p = _path(store)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=1))
    os.chmod(tmp, 0o600)  # credentials live here
    os.replace(tmp, p)


def _public(c: dict) -> dict:
    """The record as Mixpeek answers it: secrets in provider_config.credentials are masked."""
    out = json.loads(json.dumps(c))
    cred = (out.get("provider_config") or {}).get("credentials") or {}
    for k in ("secret_access_key", "session_token", "private_key", "password", "client_secret", "api_key"):
        if cred.get(k):
            cred[k] = "********"
    if isinstance(cred.get("headers"), dict):  # http_api: the Authorization header lives here
        cred["headers"] = {k: "********" for k in cred["headers"]}
    return out


def _check(provider_type: str, cfg) -> None:
    if provider_type == "http_api":
        errs = http_api.config_errors(cfg)
        if errs:
            raise ConnectionError_("invalid provider_config: " + "; ".join(errs))


def create(store, body: dict) -> dict:
    for k in ("name", "provider_type", "provider_config"):
        if not body.get(k) and not (k == "provider_config" and body.get(k) == {}):  # {} is a whole http_api config
            raise ConnectionError_(f"{k} is required")
    _check(body["provider_type"], body["provider_config"])
    with _LOCK:
        rows = _load(store)
        if any(r["name"] == body["name"] for r in rows.values()):
            raise ConnectionError_(f"a connection named '{body['name']}' already exists")
        now = _now()
        c = {"connection_id": f"conn_{secrets.token_hex(6)}", "internal_id": "local", "provider_type": body["provider_type"],
             "provider_config": body["provider_config"], "write_enabled": bool(body.get("write_enabled", False)),
             "name": body["name"], "description": body.get("description"), "status": "ACTIVE", "is_active": True,
             "last_used_at": None, "last_error": None, "consecutive_failures": 0, "created_at": now, "updated_at": now,
             "created_by_user_id": "local", "metadata": body.get("metadata") or {}}
        if body.get("test_before_save"):
            t = test(store, c)
            if not t["success"]:
                raise ConnectionError_(f"the connection test failed: {t['message']}")
        rows[c["connection_id"]] = c
        _save(store, rows)
    return _public(c)


def get_raw(store, ident: str) -> dict:
    rows = _load(store)
    c = rows.get(ident) or next((r for r in rows.values() if r["name"] == ident), None)
    if c is None:
        raise KeyError(f"connection '{ident}' not found")
    return c


def get(store, ident: str) -> dict:
    return _public(get_raw(store, ident))


def list_(store, body: dict | None = None, limit: int = 20, offset: int = 0) -> dict:
    body = body or {}
    rows = [r for r in _load(store).values()
            if (not body.get("provider_type") or r["provider_type"] == body["provider_type"])]
    rows.sort(key=lambda r: r["created_at"], reverse=True)
    page = rows[offset: offset + limit]
    return {"results": [_public(r) for r in page], "total": len(rows),
            "pagination": {"total": len(rows), "page": offset // max(limit, 1) + 1, "page_size": limit,
                           "total_pages": -(-len(rows) // max(limit, 1)), "next_page": None, "previous_page": None}}


def patch(store, ident: str, body: dict) -> dict:
    with _LOCK:
        rows = _load(store)
        c = get_raw(store, ident)
        if "provider_config" in body:
            _check(c["provider_type"], body["provider_config"])
        for k in ("name", "description", "metadata", "write_enabled", "is_active", "provider_config"):
            if k in body:
                c[k] = body[k]
        c["updated_at"] = _now()
        rows[c["connection_id"]] = c
        _save(store, rows)
    return _public(c)


def delete(store, ident: str) -> dict:
    with _LOCK:
        rows = _load(store)
        c = get_raw(store, ident)
        rows.pop(c["connection_id"])
        _save(store, rows)
    return {"message": f"Connection {c['connection_id']} deleted"}


# ---- reading an S3-compatible store ------------------------------------------------------------------------

def client(c: dict):
    if c["provider_type"] == "http_api":
        raise ConnectionError_("an http_api connection has no folders or files: a sync lists its items from the "
                               "API URL in source_path")
    if c["provider_type"] not in S3_LIKE:
        raise ConnectionError_(f"provider {c['provider_type']!r} runs on Mixpeek Cloud; minipeek reads "
                               f"{', '.join(S3_LIKE)}")
    try:
        import boto3
    except ImportError:
        raise ConnectionError_("S3 connections need boto3 (pip install boto3)") from None
    cfg = c["provider_config"] or {}
    cred = cfg.get("credentials") or {}
    kw = {"region_name": cfg.get("region") or "us-east-1", "endpoint_url": cfg.get("endpoint_url"),
          "verify": cfg.get("verify_ssl", True)}
    if cred.get("type") == "iam_role" or cred.get("role_arn"):
        return _role_session(cred).client("s3", **kw)
    return boto3.client("s3", aws_access_key_id=cred.get("access_key_id"), aws_secret_access_key=cred.get("secret_access_key"),
                        aws_session_token=cred.get("session_token"), **kw)


def _role_session(cred: dict):
    """A session on the customer's role (S3RoleCredentials: role_arn, external_id), assumed with this machine's own AWS
    identity and renewed before it expires, so a sync longer than the role's hour keeps reading."""
    import boto3
    from botocore.credentials import RefreshableCredentials
    from botocore.session import get_session

    if not cred.get("role_arn") or not cred.get("external_id"):
        raise ConnectionError_("role credentials need role_arn and external_id")

    def assume():
        r = boto3.client("sts").assume_role(RoleArn=cred["role_arn"], RoleSessionName="minipeek-sync",
                                            ExternalId=cred["external_id"], DurationSeconds=3600)["Credentials"]
        return {"access_key": r["AccessKeyId"], "secret_key": r["SecretAccessKey"], "token": r["SessionToken"],
                "expiry_time": r["Expiration"].isoformat()}

    key = (cred["role_arn"], cred["external_id"])
    with _LOCK:
        if key not in _ROLES:
            bs = get_session()
            bs._credentials = RefreshableCredentials.create_from_metadata(assume(), assume, "sts-assume-role")
            _ROLES[key] = boto3.Session(botocore_session=bs)
        return _ROLES[key]


def split(c: dict, path: str | None) -> tuple[str, str]:
    """(bucket, prefix) for a source_path: s3://bucket/prefix, bucket/prefix, or a prefix in the config's bucket."""
    p = (path or "").strip()
    if p.startswith(("s3://", "gs://")):
        p = p.split("://", 1)[1]
        b, _, pre = p.partition("/")
        return b, pre
    b = (c["provider_config"] or {}).get("bucket_name")
    if b:
        return b, p.lstrip("/")
    b, _, pre = p.partition("/")
    if not b:
        raise ConnectionError_("source_path names no bucket and the connection has no bucket_name")
    return b, pre


def list_files(c: dict, path: str | None, max_results: int | None = None) -> list[dict]:
    cl = client(c)
    b, pre = split(c, path)
    out: list[dict] = []
    for page in cl.get_paginator("list_objects_v2").paginate(Bucket=b, Prefix=pre):
        for o in page.get("Contents") or []:
            if o["Key"].endswith("/"):
                continue
            out.append({"key": o["Key"], "bucket": b, "size": o["Size"], "etag": o["ETag"].strip('"'),
                        "modified": o["LastModified"].isoformat()})
            if max_results and len(out) >= max_results:
                return out
    return out


def _sync_url(store, connection_id: str) -> str | None:
    """The source_path of a sync reading this connection: an http_api connection has no URL of its own."""
    for ns in store.namespaces():
        for s in ns.list("syncs"):
            if s.get("connection_id") == connection_id and s.get("source_path"):
                return s["source_path"]
    return None


def test(store, c: dict | str, url: str | None = None) -> dict:
    c = get_raw(store, c) if isinstance(c, str) else c
    if c["provider_type"] == "http_api":
        return http_api.test(c["provider_config"], url or _sync_url(store, c["connection_id"]))
    try:
        cl = client(c)
        b = (c["provider_config"] or {}).get("bucket_name")
        if b:
            cl.list_objects_v2(Bucket=b, MaxKeys=1)
        else:
            cl.list_buckets()
        return {"success": True, "message": "Connection successful", "details": {"bucket_name": b}}
    except ConnectionError_ as e:
        return {"success": False, "message": str(e), "details": None}
    except Exception as e:  # noqa: BLE001 - the test reports what the store said
        return {"success": False, "message": f"{type(e).__name__}: {str(e)[:300]}", "details": None}


def folders(store, ident: str, path: str | None = None) -> dict:
    c = get_raw(store, ident)
    cl = client(c)
    b, pre = split(c, path)
    pre = pre if not pre or pre.endswith("/") else pre + "/"
    r = cl.list_objects_v2(Bucket=b, Prefix=pre, Delimiter="/")
    return {"folders": [{"path": f"{b}/{p['Prefix']}", "name": p["Prefix"][len(pre):].rstrip("/")}
                        for p in r.get("CommonPrefixes") or []], "path": f"{b}/{pre}"}


def files(store, ident: str, path: str | None = None, max_results: int | None = None) -> dict:
    c = get_raw(store, ident)
    fs = list_files(c, path, max_results)
    return {"files": [{"path": f"{f['bucket']}/{f['key']}", "name": f["key"].rsplit("/", 1)[-1], "size": f["size"],
                       "modified_at": f["modified"]} for f in fs], "total": len(fs)}


def matches(f: dict, filters: dict | None) -> bool:
    """FileFilters: include and exclude glob patterns, sizes and modified times."""
    if not filters:
        return True
    name = f["key"]
    inc, exc = filters.get("include_patterns"), filters.get("exclude_patterns")
    base = name.rsplit("/", 1)[-1]
    if inc and not any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(base, p) for p in inc):
        return False
    if exc and any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(base, p) for p in exc):
        return False
    if filters.get("min_size_bytes") is not None and f["size"] < filters["min_size_bytes"]:
        return False
    if filters.get("max_size_bytes") is not None and f["size"] > filters["max_size_bytes"]:
        return False
    if filters.get("modified_after") and f["modified"] < filters["modified_after"]:
        return False
    if filters.get("modified_before") and f["modified"] > filters["modified_before"]:
        return False
    return True


def fetch(c: dict, bucket: str, key: str) -> bytes:
    return client(c).get_object(Bucket=bucket, Key=key)["Body"].read()
