"""Local storage, laid out the way Mixpeek lays out a namespace: documents in .mvs, configuration beside them.

    <root>/mvs/ns/<namespace_id>/       the namespace's documents and objects, an MVS v2 namespace (mvs.py)
        exists.json
        wal/<desc(n)>.wal               one commit per write
    <root>/namespaces/<name>/           the control plane (what Mixpeek keeps in its database)
        namespace.json                  the namespace record
        resources.json                  buckets, collections, retrievers, taxonomies, clusters
        batches.json

Every document is one MVS point, as Mixpeek writes it: the point id is the document_id, the vectors are named by
their vector index, and the payload is the document (document_id, collection_id, your fields at your paths,
metadata, _internal). A bucket's objects are points too, in the bucket's system collection mvs_bucket_<bucket_id>
(named under _internal.collection_id), as on Mixpeek.

A write commits only what changed. A read replays commits it hasn't seen, so a second process (an MCP agent, the
CLI) sees the server's writes and the server sees theirs.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import threading
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from . import mvs

RESOURCE_KINDS = ("buckets", "collections", "retrievers", "taxonomies", "clusters", "cluster_triggers", "triggers",
                  "taxonomy_events", "models", "syncs", "sync_jobs")
PREFIX = {"namespaces": "ns", "buckets": "bkt", "collections": "col", "retrievers": "ret", "taxonomies": "tax",
          "clusters": "clu", "cluster_triggers": "trig", "triggers": "trig", "taxonomy_events": "txe", "models": "mdl", "syncs": "sync", "sync_jobs": "sjob", "objects": "obj", "documents": "doc", "batches": "btch", "executions": "exe"}
NAME_FIELD = {"buckets": "bucket_name", "collections": "collection_name", "retrievers": "retriever_name",
              "taxonomies": "taxonomy_name", "clusters": "cluster_name", "cluster_triggers": "trigger_id",
              "triggers": "trigger_id", "taxonomy_events": "event_id", "models": "model_id",
              "syncs": "sync_config_id", "sync_jobs": "sync_job_id"}
ID_FIELD = {"buckets": "bucket_id", "collections": "collection_id", "retrievers": "retriever_id",
            "taxonomies": "taxonomy_id", "clusters": "cluster_id", "cluster_triggers": "trigger_id",
            "triggers": "trigger_id", "taxonomy_events": "event_id", "models": "model_id",
            "syncs": "sync_config_id", "sync_jobs": "sync_job_id"}
POINT_ID = {"collections": "document_id", "buckets": "object_id"}
GROUP_FIELD = {"collections": "collection_id", "buckets": "bucket_id"}
SYSTEM = "mvs_bucket_"
COMMIT_OPS = 4096


def new_id(kind: str) -> str:
    return f"{PREFIX[kind]}_{secrets.token_hex(5)}"


class NotFound(KeyError):
    def __init__(self, kind: str, ident: str):
        super().__init__(f"{kind[:-1] if kind.endswith('s') else kind} '{ident}' not found")
        self.kind, self.ident = kind, ident

    def __str__(self) -> str:
        return self.args[0]


class Conflict(ValueError):
    pass


def _to_point(kind: str, row: dict, group_name: str | None = None) -> tuple:
    """("upsert", point id, vectors, payload, payload JSON bytes): the bytes double as the row's fingerprint.
    The payload names its collection under _internal (collection_name; for objects the system collection id), so a
    .mvs namespace read on its own says which collection each point belongs to."""
    payload = {k: v for k, v in row.items() if k != "_vectors"}
    if kind == "buckets":
        payload["_internal"] = {**(payload.get("_internal") or {}), "collection_id": SYSTEM + str(row["bucket_id"])}
    elif group_name is not None:
        payload["_internal"] = {**(payload.get("_internal") or {}), "collection_name": group_name}
    return ("upsert", str(row[POINT_ID[kind]]), dict(row.get("_vectors") or {}), payload, mvs._json_bytes(payload))


def _to_row(payload: dict, vectors: dict) -> tuple[tuple[str, str] | None, dict]:
    row = dict(payload)
    internal = row.get("_internal")
    if isinstance(internal, dict) and str(internal.get("collection_id", "")).startswith(SYSTEM):
        rest = {k: v for k, v in internal.items() if k != "collection_id"}
        if rest:
            row["_internal"] = rest
        else:
            row.pop("_internal")
        group = ("buckets", str(row.get("bucket_id") or internal["collection_id"][len(SYSTEM):]))
    elif "document_id" in row and row.get("collection_id"):
        group = ("collections", str(row["collection_id"]))
        if isinstance(internal, dict) and "collection_name" in internal:
            rest = {k: v for k, v in internal.items() if k != "collection_name"}
            if rest:
                row["_internal"] = rest
            else:
                row.pop("_internal")
    else:
        group = None
    if vectors:
        row["_vectors"] = vectors
    return group, row


def _same_vectors(a: dict, b: dict) -> bool:
    if a.keys() != b.keys():
        return False
    for k, v in a.items():
        w = b[k]
        if v is w:
            continue
        if isinstance(v, dict) or isinstance(w, dict):
            if v != w:
                return False
        elif not np.array_equal(np.asarray(v, np.float32), np.asarray(w, np.float32)):
            return False
    return True


class Namespace:
    """One namespace: its configuration in JSON, its rows in a .mvs namespace, cached in memory."""

    def __init__(self, root: Path, record: dict, plane: mvs.Plane):
        self.dir = root
        self.state = root
        self.record = record
        self.plane = plane
        self._lock = threading.RLock()
        self._resources: dict[str, dict[str, dict]] = {k: {} for k in RESOURCE_KINDS}
        res = self.dir / "resources.json"
        if res.exists():
            loaded = json.loads(res.read_text())
            for k in RESOURCE_KINDS:
                self._resources[k] = loaded.get(k, {})
        self.batches: dict[str, dict] = json.loads((self.dir / "batches.json").read_text()) if (self.dir / "batches.json").exists() else {}
        self._head = 0
        self._wal_mtime: int | None = None
        self._points: dict[str, tuple[tuple[str, str] | None, dict]] = {}
        self._groups: dict[tuple[str, str], list[dict]] | None = None
        self._fp: dict[str, bytes] = {}

    @property
    def id(self) -> str:
        return self.record["namespace_id"]

    @property
    def name(self) -> str:
        return self.record["namespace_name"]

    # ---- configs -------------------------------------------------------------------------------------------
    def _save_resources(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        # batches first and both atomic: a reader that sees the new resources.json mtime must find the batches
        # written with it, not a half-written or older batches.json (a lost resubmit, 12-10)
        btmp = self.dir / "batches.json.tmp"
        btmp.write_text(json.dumps(self.batches, indent=1, default=str))
        os.replace(btmp, self.dir / "batches.json")
        tmp = self.dir / "resources.json.tmp"
        tmp.write_text(json.dumps(self._resources, indent=1, default=str))
        os.replace(tmp, self.dir / "resources.json")
        self._res_mtime = (self.dir / "resources.json").stat().st_mtime_ns

    def save(self) -> None:
        with self._lock:
            self._save_resources()

    def refresh(self) -> None:
        """Read again what another process (an MCP agent, the CLI) wrote since this process last looked."""
        res = self.dir / "resources.json"
        with self._lock:  # the same lock save() holds while it writes and records its mtime
            try:
                m = res.stat().st_mtime_ns
            except FileNotFoundError:
                return
            if m == getattr(self, "_res_mtime", None):
                return
            loaded = json.loads(res.read_text())
            for k in RESOURCE_KINDS:
                self._resources[k] = loaded.get(k, {})
            b = self.dir / "batches.json"
            if b.exists():
                self.batches = json.loads(b.read_text())
            self._res_mtime = m

    def list(self, kind: str) -> list[dict]:
        self.refresh()
        return list(self._resources[kind].values())

    def get(self, kind: str, ident: str) -> dict:
        """A resource by id or by name, as Mixpeek resolves identifiers."""
        self.refresh()
        r = self._resources[kind].get(ident)
        if r is None:
            r = next((x for x in self._resources[kind].values() if x.get(NAME_FIELD[kind]) == ident), None)
        if r is None:
            raise NotFound(kind, ident)
        return r

    def find(self, kind: str, ident: str) -> dict | None:
        try:
            return self.get(kind, ident)
        except NotFound:
            return None

    def put(self, kind: str, record: dict) -> dict:
        with self._lock:
            idf, nf = ID_FIELD[kind], NAME_FIELD[kind]
            other = next((x for x in self._resources[kind].values() if x.get(nf) == record.get(nf)
                          and x.get(idf) != record.get(idf)), None)
            if other is not None:
                raise Conflict(f"a {kind[:-1]} named '{record.get(nf)}' already exists ({other[idf]})")
            record.setdefault(idf, new_id(kind))
            self._resources[kind][record[idf]] = record
            self._save_resources()
            return record

    def delete(self, kind: str, ident: str) -> dict:
        with self._lock:
            r = self.get(kind, ident)
            if kind in ("buckets", "collections"):
                self.write_rows(kind, r[ID_FIELD[kind]], [])
            del self._resources[kind][r[ID_FIELD[kind]]]
            self._save_resources()
            return r

    # ---- rows: the .mvs namespace ----------------------------------------------------------------------------
    def _sync(self) -> None:
        """Fold in the commits this process hasn't read. The WAL directory's mtime moves on every new commit, so
        an unchanged namespace costs one stat."""
        wal = self.plane.prefix(self.id) / "wal"
        try:
            m = wal.stat().st_mtime_ns
        except FileNotFoundError:
            m = None
        if m == self._wal_mtime and self._groups is not None:
            return
        head = self.plane.head(self.id) if m is not None else 0
        if head < self._head:  # the namespace was dropped and written again: read it from the start
            self._head, self._points, self._fp = 0, {}, {}
        if head > self._head:
            for c in self.plane.read(self.id, after=self._head):
                self._fold(c["ops"])
                self._head = c["commit"]
            self._groups = None
        self._wal_mtime = m
        if self._groups is None:
            groups: dict[tuple[str, str], list[dict]] = {}
            for g, row in self._points.values():
                if g is not None:
                    groups.setdefault(g, []).append(row)
            self._groups = groups

    def _fold(self, ops: list[tuple], own: bool = False) -> None:
        """`own`: ops this process built from caller rows, so payloads are parsed again from their bytes."""
        for op in ops:
            k = op[0]
            if k == "upsert":
                pid, vecs, pay = op[1], op[2], op[3]
                prev = self._points.get(pid)
                merged = {**(prev[1].get("_vectors") or {}), **vecs} if prev else dict(vecs)
                # a fresh row, so a caller editing rows in place never edits what the fingerprint describes
                self._points[pid] = _to_row(json.loads(op[4]) if own else pay, merged)
                self._fp[pid] = op[4] if len(op) > 4 else mvs._json_bytes(pay)
            elif k == "delete":
                self._points.pop(op[1], None)
                self._fp.pop(op[1], None)
            else:  # patch, delete_by_filter, delete_namespace: minipeek doesn't write them; fold as the format says
                rows = {pid: {"payload": {k2: v for k2, v in r.items() if k2 != "_vectors"}, "vectors": r.get("_vectors") or {}}
                        for pid, (_, r) in self._points.items()}
                mvs.apply(rows, op)
                self._points = {pid: _to_row(r["payload"], r["vectors"]) for pid, r in rows.items()}
                self._fp.clear()

    def _commit(self, ops: list[tuple]) -> None:
        """Commit ops in groups of COMMIT_OPS and fold them in."""
        for i in range(0, len(ops), COMMIT_OPS):
            chunk = ops[i: i + COMMIT_OPS]
            n = self.plane.commit(self.id, chunk)
            if n == self._head + 1:
                self._fold(chunk, own=True)
                self._head = n
                try:
                    self._wal_mtime = (self.plane.prefix(self.id) / "wal").stat().st_mtime_ns
                except FileNotFoundError:
                    pass
            else:  # another process committed in between: read everything up to ours, in order
                self._wal_mtime = None
                self._sync()
        self._groups = None

    def rows(self, kind: str, ident: str) -> list[dict]:
        r = self.get(kind, ident)
        with self._lock:
            self._sync()
            return self._groups.setdefault((kind, r[ID_FIELD[kind]]), [])

    def write_rows(self, kind: str, ident: str, rows: Iterable[dict]) -> None:
        """Make the group hold exactly these rows: upsert what changed, delete what is gone."""
        r = self.get(kind, ident)
        with self._lock:
            self._sync()
            gid = r[ID_FIELD[kind]]
            rows = list(rows)
            if any(row.get(GROUP_FIELD[kind]) not in (None, gid) for row in rows):
                raise Conflict(f"rows for {kind[:-1]} {gid} name another one")
            rows = [row if row.get(GROUP_FIELD[kind]) == gid else {**row, GROUP_FIELD[kind]: gid} for row in rows]
            keep = {str(x[POINT_ID[kind]]) for x in rows}
            ops: list[tuple] = []
            for pid, (g, old) in list(self._points.items()):
                if g == (kind, gid) and pid not in keep:
                    ops.append(("delete", pid))
            for row in rows:
                pid = str(row[POINT_ID[kind]])
                op = _to_point(kind, row, r.get(NAME_FIELD[kind]))
                prev = self._points.get(pid)
                if prev is not None:
                    old = prev[1]
                    fp = self._fp.get(pid)
                    new_fp = op[4]
                    old_vecs, new_vecs = old.get("_vectors") or {}, row.get("_vectors") or {}
                    if fp == new_fp and _same_vectors(old_vecs, new_vecs):
                        continue
                    if not set(old_vecs) <= set(new_vecs):  # a vector removed: upsert merges vectors, so delete first
                        ops.append(("delete", pid))
                ops.append(op)
            self._commit(ops)

    def upsert_rows(self, kind: str, ident: str, new: list[dict], key_field: str) -> None:
        r = self.get(kind, ident)
        with self._lock:
            self._sync()
            if any(row.get(GROUP_FIELD[kind]) not in (None, r[ID_FIELD[kind]]) for row in new):
                raise Conflict(f"rows for {kind[:-1]} {r[ID_FIELD[kind]]} name another one")
            self._commit([_to_point(kind, {GROUP_FIELD[kind]: r[ID_FIELD[kind]], **row}, r.get(NAME_FIELD[kind])) for row in new])

    def all_documents(self) -> list[dict]:
        out = []
        for c in self.list("collections"):
            out.extend(self.rows("collections", c["collection_id"]))
        return out


class Store:
    """Every namespace under one root directory (MINIPEEK_HOME, default ~/.minipeek)."""

    def __init__(self, root: str | Path | None = None):
        from . import __version__, events

        self.root = Path(root or os.environ.get("MINIPEEK_HOME") or Path.home() / ".minipeek").resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.control = self.root / "namespaces"
        self.control.mkdir(exist_ok=True)
        self.plane = mvs.Plane(self.root / "mvs", created_by=f"minipeek {__version__}")
        events.bind(self.root)
        self._ns: dict[str, Namespace] = {}
        self._lock = threading.RLock()
        self.rescan()

    def namespaces(self) -> list[Namespace]:
        self.rescan()
        return list(self._ns.values())

    def rescan(self) -> None:
        for d in sorted(p for p in self.control.iterdir() if p.is_dir()):
            f = d / "namespace.json"
            if f.exists():
                rec = json.loads(f.read_text())
                if rec["namespace_id"] not in self._ns:
                    self._ns[rec["namespace_id"]] = Namespace(d, rec, self.plane)
        for nid in [k for k, n in self._ns.items() if not (n.dir / "namespace.json").exists()]:
            del self._ns[nid]

    def namespace(self, ident: str) -> Namespace:
        ns = self._ns.get(ident) or next((n for n in self._ns.values() if n.name == ident), None)
        if ns is None:
            self.rescan()
            ns = self._ns.get(ident) or next((n for n in self._ns.values() if n.name == ident), None)
        if ns is None:
            raise NotFound("namespaces", ident)
        return ns

    def find_namespace(self, ident: str) -> Namespace | None:
        try:
            return self.namespace(ident)
        except NotFound:
            return None

    def create_namespace(self, record: dict[str, Any]) -> Namespace:
        with self._lock:
            name = record["namespace_name"]
            if self.find_namespace(name):
                raise Conflict(f"a namespace named '{name}' already exists")
            if "/" in name or name in (".", "..") or not name.strip():
                raise Conflict(f"'{name}' can't name a namespace")
            record.setdefault("namespace_id", new_id("namespaces"))
            d = self.control / name
            d.mkdir(parents=True, exist_ok=True)
            self.plane.drop(record["namespace_id"])
            self.plane.create(record["namespace_id"])
            (d / "namespace.json").write_text(json.dumps(record, indent=1, default=str))
            ns = Namespace(d, record, self.plane)
            ns.save()
            self._ns[record["namespace_id"]] = ns
            return ns

    def update_namespace(self, ns: Namespace, fields: dict) -> Namespace:
        with self._lock:
            ns.record.update({k: v for k, v in fields.items() if k not in ("namespace_id",)})
            (ns.dir / "namespace.json").write_text(json.dumps(ns.record, indent=1, default=str))
            return ns

    def delete_namespace(self, ident: str) -> dict:
        with self._lock:
            ns = self.namespace(ident)
            shutil.rmtree(ns.dir)
            self.plane.drop(ns.id)
            del self._ns[ns.id]
            return ns.record
