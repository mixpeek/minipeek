"""Namespace snapshots and clone, on Mixpeek's routes and answers (/v1/namespaces/{n}/snapshots..., /clone).

A snapshot is the namespace's configuration (its exported manifest) plus every object and every document with its
vectors, kept under the store's snapshots/ directory with a sha256 of each part. Restore applies the manifest to the
target namespace, maps bucket and collection ids from the snapshot's to the target's by name, and writes the
records back with their own object and document ids. A clone is a snapshot restored into a new namespace.

    POST   .../snapshots                     {task_id, snapshot_id, message}; taken before the answer here
    POST   .../snapshots/list                newest first, skip and limit (20, at most 100)
    GET    .../snapshots/{s}                 SnapshotDetailResponse
    DELETE .../snapshots/{s}                 {message, snapshot_id}
    GET    .../snapshots/{s}/verify          SnapshotVerifyResponse: every part present and its digest equal
    POST   .../snapshots/{s}/restore         into target_namespace_name, or in place with confirm_in_place: true
    POST   /v1/namespaces/{n}/clone          CloneNamespaceResponse; mode branch is refused, as on Cloud
"""
from __future__ import annotations

import copy
import hashlib
import json
import secrets
import shutil
from datetime import datetime, timezone
from pathlib import Path

import yaml


class SnapshotError(ValueError):
    def __init__(self, msg: str, status: int = 422):
        super().__init__(msg)
        self.status = status


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dir(svc, ns_id: str) -> Path:
    return svc.store.root / "snapshots" / ns_id


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def take(svc, ns, body: dict | None = None, kind: str = "manual") -> dict:
    body = body or {}
    if body.get("import_from"):
        raise SnapshotError("import_from reads a snapshot from another Mixpeek plane; minipeek takes its own only")
    sid = f"snap_{secrets.token_hex(6)}"
    d = _dir(svc, ns.id) / sid
    d.mkdir(parents=True)
    vectors = body.get("include_vectors", True) is not False
    manifest = svc.export_manifest(ns, seed=False).encode()
    buckets = {b["bucket_name"]: ns.rows("buckets", b["bucket_id"]) for b in ns.list("buckets")}
    cols = {}
    for c in ns.list("collections"):
        rows = ns.rows("collections", c["collection_id"])
        cols[c["collection_name"]] = rows if vectors else [{k: v for k, v in r.items() if k != "_vectors"} for r in rows]
    parts = {"manifest.yaml": manifest,
             "objects.json": json.dumps(buckets, default=str, sort_keys=True).encode(),
             "documents.json": json.dumps(cols, default=str, sort_keys=True).encode()}
    for name, b in parts.items():
        (d / name).write_bytes(b)
    now = _now()
    rec = {"snapshot_id": sid, "namespace_id": ns.id, "namespace_name": ns.name, "internal_id": "local",
           "snapshot_type": kind, "status": "completed", "created_at": now, "dispatch_at": now, "completed_at": now,
           "expires_at": None, "schema_version": 1, "s3_prefix": str(d), "s3_objects_copied": False,
           "include_vectors": vectors, "error": None, "task_id": f"task_{secrets.token_hex(8)}",
           "manifest": {"artifacts": {n: {"sha256": _sha(b), "bytes": len(b)} for n, b in parts.items()},
                        "buckets": {k: len(v) for k, v in buckets.items()},
                        "collections": {k: len(v) for k, v in cols.items()}}}
    (d / "snapshot.json").write_text(json.dumps(rec, indent=1))
    return rec


def _get(svc, ns, sid: str) -> dict:
    p = _dir(svc, ns.id) / sid / "snapshot.json"
    if not p.exists():
        raise SnapshotError(f"namespace '{ns.name}' has no snapshot '{sid}'", 404)
    return json.loads(p.read_text())


def detail(svc, ns, sid: str) -> dict:
    return _get(svc, ns, sid)


def list_(svc, ns, body: dict | None = None) -> dict:
    body = body or {}
    root = _dir(svc, ns.id)
    rows = [json.loads(p.read_text()) for p in root.glob("*/snapshot.json")] if root.exists() else []
    rows.sort(key=lambda r: r["created_at"], reverse=True)
    skip, limit = int(body.get("skip") or 0), min(int(body.get("limit") or 20), 100)
    return {"results": rows[skip: skip + limit], "total_count": len(rows)}


def delete(svc, ns, sid: str) -> dict:
    _get(svc, ns, sid)
    shutil.rmtree(_dir(svc, ns.id) / sid)
    return {"message": f"Snapshot {sid} deleted", "snapshot_id": sid}


def verify(svc, ns, sid: str) -> dict:
    rec = _get(svc, ns, sid)
    d = _dir(svc, ns.id) / sid
    issues, ok = [], 0
    for name, meta in rec["manifest"]["artifacts"].items():
        p = d / name
        if not p.exists():
            issues.append(f"{name} is missing")
        elif _sha(p.read_bytes()) != meta["sha256"]:
            issues.append(f"{name} does not match its sha256")
        else:
            ok += 1
    return {"snapshot_id": sid, "status": rec["status"], "restorable": not issues, "issues": issues,
            "collections_verified": len(rec["manifest"]["collections"]) if not issues else 0,
            "vector_source": "snapshot" if rec.get("include_vectors") else None,
            "vector_capture": "full" if rec.get("include_vectors") else "none", "frontier": None, "mongo_backup": None,
            "digests_verified": ok, "last_restore": rec.get("last_restore")}


def _remap(x, ids: dict[str, str]):
    if isinstance(x, str):
        return ids.get(x, x)
    if isinstance(x, dict):
        return {k: _remap(v, ids) for k, v in x.items()}
    if isinstance(x, list):
        return [_remap(v, ids) for v in x]
    return x


def _restore_into(svc, src_dir: Path, rec: dict, target_name: str, namespace_id: str | None = None):
    text = (src_dir / "manifest.yaml").read_text()
    m = yaml.safe_load(text) or {}
    for p in m.get("parameters") or []:
        if p.get("name") == "namespace":
            p["default"] = target_name
    if namespace_id is not None and svc.store.find_namespace(target_name) is None:
        svc.create_namespace({"namespace_name": target_name, "namespace_id": namespace_id})
    res = svc.apply_manifest(yaml.safe_dump(m, sort_keys=False))
    if not res["success"]:
        raise SnapshotError(f"the snapshot's configuration did not apply: {res['errors'][:2]}")
    tgt = svc.ns(target_name)
    old = json.loads(Path(src_dir / "snapshot.json").read_text())
    objs = json.loads((src_dir / "objects.json").read_text())
    docs = json.loads((src_dir / "documents.json").read_text())
    ids: dict[str, str] = {old["namespace_id"]: tgt.id}
    for name, rows in objs.items():
        b = tgt.find("buckets", name)
        for r in rows[:1]:
            ids[r["bucket_id"]] = b["bucket_id"]
    for name, rows in docs.items():
        c = tgt.find("collections", name)
        for r in rows[:1]:
            if r.get("collection_id"):
                ids[r["collection_id"]] = c["collection_id"]
    for name, rows in objs.items():
        b = tgt.find("buckets", name)
        tgt.write_rows("buckets", b["bucket_id"], [_remap(copy.deepcopy(r), ids) for r in rows])
    for name, rows in docs.items():
        c = tgt.find("collections", name)
        tgt.write_rows("collections", c["collection_id"], [_remap(copy.deepcopy(r), ids) for r in rows])
    return tgt, sum(len(v) for v in objs.values()), sum(len(v) for v in docs.values()), res


def restore(svc, ns, sid: str, body: dict | None = None) -> dict:
    body = body or {}
    rec = _get(svc, ns, sid)
    if body.get("restore_point"):
        raise SnapshotError("restore_point replays a write log to a moment; minipeek restores the snapshot as taken")
    d = _dir(svc, ns.id) / sid
    target = body.get("target_namespace_name")
    if target:
        if svc.store.find_namespace(target) is not None:
            raise SnapshotError(f"a namespace named '{target}' already exists", 409)
        tgt, _, _, _ = _restore_into(svc, d, rec, target)
    else:
        if body.get("confirm_in_place") is not True:
            raise SnapshotError("restoring in place deletes the namespace's current data: send confirm_in_place: true, "
                                "or target_namespace_name to restore into a new namespace")
        keep = svc.store.root / "snapshots" / f".restore_{sid}"
        shutil.copytree(_dir(svc, ns.id), keep)  # the namespace's snapshots outlive its data being replaced
        name, nid = ns.name, ns.id
        svc.store.delete_namespace(nid)
        shutil.copytree(keep, _dir(svc, nid), dirs_exist_ok=True)
        shutil.rmtree(keep)
        tgt, _, _, _ = _restore_into(svc, d, rec, name, namespace_id=nid)
    rec["last_restore"] = {"at": _now(), "target_namespace_id": tgt.id}
    (d / "snapshot.json").write_text(json.dumps(rec, indent=1))
    return {"task_id": f"task_{secrets.token_hex(8)}", "snapshot_id": sid, "target_namespace_id": tgt.id,
            "message": f"Restored snapshot {sid} into {tgt.name}", "restore_point": None, "fork_id": None,
            "resolved_seq": None, "isolated": bool(body.get("isolated"))}


def clone(svc, ns, body: dict) -> dict:
    if not body.get("namespace_name"):
        raise SnapshotError("namespace_name is required: the clone's name")
    if (body.get("mode") or "copy") != "copy":
        raise SnapshotError("mode branch is not available (as on Cloud); use mode copy")
    if body.get("source_organization_id"):
        raise SnapshotError("source_organization_id clones across organizations; minipeek has one")
    if svc.store.find_namespace(body["namespace_name"]) is not None:
        raise SnapshotError(f"a namespace named '{body['namespace_name']}' already exists", 409)
    rec = take(svc, ns, {"include_vectors": True}, kind="clone")
    d = _dir(svc, ns.id) / rec["snapshot_id"]
    tgt, n_obj, n_doc, res = _restore_into(svc, d, rec, body["namespace_name"])
    shutil.rmtree(d)
    if body.get("description"):
        svc.store.update_namespace(tgt, {"description": body["description"]})
    rets = tgt.list("retrievers")
    return {"namespace": svc.ns(tgt.id).record, "source_namespace_id": ns.id, "status": "COMPLETED",
            "task_id": rec["task_id"],
            "cloned_resources": {"buckets": len(tgt.list("buckets")), "collections": len(tgt.list("collections")),
                                 "retrievers": len(rets), "objects": n_obj, "documents": n_doc},
            "primary_retriever_id": rets[0]["retriever_id"] if rets else None}
