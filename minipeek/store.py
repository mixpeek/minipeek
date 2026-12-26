"""Local storage, laid out the way Mixpeek lays out a namespace, and all of it in the MVS format.

    <root>/mvs/ns/<namespace_id>/       the namespace's documents and objects, an MVS v2 namespace (mvs.py)
        exists.json
        wal/<desc(n)>.wal               one commit per write
    <root>/state/ns/store/              the namespace records (what Mixpeek keeps in its database), state.py
    <root>/state/ns/ns-<namespace_id>/  the namespace's buckets, collections, retrievers, taxonomies, clusters, batches
    <root>/namespaces/<name>/uploads/   uploaded files, the only thing still kept under namespaces/

Every document is one MVS point, as Mixpeek writes it: the point id is the document_id, the vectors are named by
their vector index, and the payload is the document (document_id, collection_id, your fields at your paths,
metadata, _internal). A bucket's objects are points too, in the bucket's system collection mvs_bucket_<bucket_id>
(named under _internal.collection_id), as on Mixpeek. A resource or a batch is a row of the namespace's state table:
resource:<kind>:<id> and batch:<batch_id>.

A write commits only what changed. A read replays commits it hasn't seen, so a second process (an MCP agent, the
CLI) sees the server's writes and the server sees theirs. A store an older minipeek wrote (namespace.json,
resources.json, batches.json) is imported into the tables the first time it is opened, and each file it read is
renamed to <name>.imported.
"""

from __future__ import annotations

import json
import secrets
import shutil
import threading
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from . import mvs, state
from .state import Table, import_rows, mark_imported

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
        # the format's sparse kind decodes as arrays; kept as lists, as it was written, so it compares and serializes
        row["_vectors"] = {k: ({"indices": [int(i) for i in v["indices"]], "values": [float(x) for x in v["values"]]}
                               if isinstance(v, dict) else v) for k, v in vectors.items()}
    return group, row


def _same_vectors(a: dict, b: dict) -> bool:
    if a.keys() != b.keys():
        return False
    for k, v in a.items():
        w = b[k]
        if v is w:
            continue
        if isinstance(v, dict) or isinstance(w, dict):  # sparse: {indices, values}
            if not (isinstance(v, dict) and isinstance(w, dict)) or v.keys() != w.keys() or any(
                    not np.array_equal(np.asarray(v[x]), np.asarray(w[x])) for x in v):
                return False
        elif not np.array_equal(np.asarray(v, np.float32), np.asarray(w, np.float32)):
            return False
    return True


def _rid(kind: str, ident: str) -> str:
    return f"resource:{kind}:{ident}"


class Namespace:
    """One namespace: its configuration as rows of a state table, its rows in a .mvs namespace, cached in memory."""

    def __init__(self, root: Path, record: dict, plane: mvs.Plane, state_plane: mvs.Plane | None = None):
        self.dir = root  # uploads live here; nothing else does
        self.state = root
        self.record = record
        self.plane = plane
        self.state_plane = state_plane or mvs.Plane(plane.root.parent / "state", created_by=plane.created_by)
        self.table = Table(self.state_plane, f"ns-{record['namespace_id']}")
        self._lock = threading.RLock()
        self._resources: dict[str, dict[str, dict]] = {k: {} for k in RESOURCE_KINDS}
        self.batches: dict[str, dict] = {}
        self._known: dict[str, bytes] = {}  # row id -> the bytes this view was read from or last committed
        self._import_files()
        self._load()
        self._head = 0
        self._wal_mtime: int | None = None
        self._points: dict[str, tuple[tuple[str, str] | None, dict]] = {}
        self._groups: dict[tuple[str, str], list[dict]] | None = None
        self._fp: dict[str, bytes] = {}
        self._media: tuple[tuple, frozenset[str]] | None = None  # (what it was built from, the refs)

    def _import_files(self) -> None:
        """What an older minipeek kept in JSON files beside the namespace, imported into its table once."""
        files = {n: self.dir / n for n in ("resources.json", "batches.json", "adapters.json", "taxonomy_analytics_runs.json")}
        ups = sorted((self.dir / "uploads").glob("*/upload.json")) if (self.dir / "uploads").is_dir() else []
        if not any(f.exists() for f in files.values()) and not ups:
            return
        rows: dict[str, dict] = {}
        read = lambda f: json.loads(f.read_text()) if f.exists() else {}  # noqa: E731
        res = read(files["resources.json"])
        for k in RESOURCE_KINDS:
            for rid, rec in (res.get(k) or {}).items():
                rows[_rid(k, rid)] = rec
        for bid, bt in read(files["batches.json"]).items():
            rows[f"batch:{bid}"] = bt
        for bid, st in read(files["adapters.json"]).items():
            rows[f"adapter:{bid}"] = st
        for rid, run in read(files["taxonomy_analytics_runs.json"]).items():
            rows[f"taxonomy_run:{rid}"] = run
        for f in ups:
            rows[f"upload:{f.parent.name}"] = json.loads(f.read_text())
        rows = json.loads(json.dumps(rows, default=str))
        import_rows(self.table, rows)
        for f in [*files.values(), *ups]:
            if f.exists():
                mark_imported(f)

    def _load(self) -> None:
        """This view of the resources and batches, from the table."""
        res: dict[str, dict[str, dict]] = {k: {} for k in RESOURCE_KINDS}
        batches: dict[str, dict] = {}
        known: dict[str, bytes] = {}
        for rid, p in self.table.rows().items():
            if rid.startswith("resource:"):
                _, kind, ident = rid.split(":", 2)
                if kind in res:
                    res[kind][ident] = p
                    known[rid] = self.table.fingerprint(rid)
            elif rid.startswith("batch:"):
                batches[rid[6:]] = p
                known[rid] = self.table.fingerprint(rid)
        self.table.take_touched()
        self._resources, self.batches, self._known = res, batches, known

    @property
    def id(self) -> str:
        return self.record["namespace_id"]

    @property
    def name(self) -> str:
        return self.record["namespace_name"]

    # ---- configs -------------------------------------------------------------------------------------------
    def _save_resources(self) -> None:
        """Commit the resources and batches that changed since this view was read, in one commit: a reader sees a
        resource and the batch written with it together, or neither (a lost resubmit, 12-10)."""
        want: dict[str, dict] = {}
        for k in RESOURCE_KINDS:
            for ident, rec in self._resources[k].items():
                want[_rid(k, ident)] = rec
        for bid, bt in self.batches.items():
            want[f"batch:{bid}"] = bt
        changes: dict[str, dict | None] = {}
        sent: dict[str, bytes] = {}
        for rid, rec in want.items():
            b = mvs._json_bytes(rec)
            if b != self._known.get(rid):
                changes[rid], sent[rid] = rec, b
        for rid in self._known.keys() - want.keys():
            changes[rid] = None
        if not changes:
            return
        self.table.put(changes)
        for rid in changes:
            if rid in sent:
                self._known[rid] = sent[rid]
            else:
                self._known.pop(rid, None)

    def save(self) -> None:
        with self._lock:
            self._save_resources()

    def refresh(self) -> None:
        """Read again what another process (an MCP agent, the CLI) wrote since this process last looked. Only a
        change to a resource or a batch reloads them; this process's own commits are its view already."""
        with self._lock:  # the same lock save() holds while it commits
            self.table.refresh()
            touched = self.table.take_touched()
            if any(r.startswith(("resource:", "batch:")) and self.table.fingerprint(r) != self._known.get(r) for r in touched):
                self._load()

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
            for c in self.plane.replay(self.id, after=self._head):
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

    def media_refs(self, fields: Iterable[str]) -> frozenset[str]:
        """Every blob a bucket object holds and every media field a collection document names, as strings.

        Built once and kept until the namespace changes: the key is the commit head and the bucket and collection
        ids, so any write (here or in another process) or a resource added or removed builds it again. /ui/media
        asks this for each file it serves, and a page of 60 thumbnails used to read every row 60 times."""
        fields = tuple(fields)
        buckets = sorted(b["bucket_id"] for b in self.list("buckets"))
        collections = sorted(c["collection_id"] for c in self.list("collections"))
        with self._lock:
            self._sync()
            key = (self._head, tuple(buckets), tuple(collections), fields)
            if self._media is not None and self._media[0] == key:
                return self._media[1]
            known: set[str] = set()
            for b in buckets:
                for o in self._groups.get(("buckets", b), ()):
                    known.update(str(bl.get("data")) for bl in o.get("blobs") or [])
            for c in collections:
                for d in self._groups.get(("collections", c), ()):
                    known.update(str(d.get(k)) for k in fields if d.get(k))
            refs = frozenset(known)
            self._media = (key, refs)
            return refs

    def all_documents(self) -> list[dict]:
        out = []
        for c in self.list("collections"):
            out.extend(self.rows("collections", c["collection_id"]))
        return out


class Store:
    """Every namespace under one root directory (MINIPEEK_HOME, default ~/.minipeek)."""

    def __init__(self, root: str | Path | None = None):
        from . import __version__, events

        self.root = state.home(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.control = self.root / "namespaces"  # uploads, under namespaces/<name>/uploads
        self.plane = mvs.Plane(self.root / "mvs", created_by=f"minipeek {__version__}")
        self.state_plane = mvs.Plane(self.root / "state", created_by=f"minipeek {__version__}")
        self.table = Table(self.state_plane, "store")
        events.bind(self.root)
        self._ns: dict[str, Namespace] = {}
        self._lock = threading.RLock()
        self._import_files()
        self.rescan()
        from . import experiments, revisions, trials

        trials._log(self.root), revisions._table(self.root), experiments.table(self.root)  # their files, imported once

    def _import_files(self) -> None:
        """namespaces/<name>/namespace.json, as an older minipeek kept the records, imported into the table once."""
        if not self.control.is_dir():
            return
        found = [(d, d / "namespace.json") for d in sorted(p for p in self.control.iterdir() if p.is_dir())
                 if (d / "namespace.json").exists()]
        if not found:
            return
        rows = {}
        for d, f in found:
            rec = json.loads(f.read_text())
            rows[f"namespace:{rec['namespace_id']}"] = {"record": rec, "folder": d.name}
        import_rows(self.table, json.loads(json.dumps(rows, default=str)))
        for d, f in found:
            Namespace(d, json.loads(f.read_text()), self.plane, self.state_plane)  # imports its own files
            mark_imported(f)

    def _folder(self, row: dict) -> Path:
        return self.control / (row.get("folder") or row["record"]["namespace_name"])

    def namespaces(self) -> list[Namespace]:
        self.rescan()
        return list(self._ns.values())

    def rescan(self) -> None:
        with self._lock:
            rows = self.table.rows("namespace:")
            for row in rows.values():
                rec = row["record"]
                ns = self._ns.get(rec["namespace_id"])
                if ns is None:
                    self._ns[rec["namespace_id"]] = Namespace(self._folder(row), rec, self.plane, self.state_plane)
                elif mvs._json_bytes(ns.record) != mvs._json_bytes(rec):  # another process updated it
                    ns.record.clear()
                    ns.record.update(rec)
            live = {r["record"]["namespace_id"] for r in rows.values()}
            for nid in [k for k in self._ns if k not in live]:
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
            nid = record["namespace_id"]
            self.plane.drop(nid)
            self.plane.create(nid)
            self.state_plane.drop(f"ns-{nid}")
            d = self.control / name
            self.table.put({f"namespace:{nid}": {"record": record, "folder": name}})
            ns = Namespace(d, record, self.plane, self.state_plane)
            ns.save()
            self._ns[nid] = ns
            return ns

    def update_namespace(self, ns: Namespace, fields: dict) -> Namespace:
        with self._lock:
            ns.record.update({k: v for k, v in fields.items() if k not in ("namespace_id",)})
            self.table.put({f"namespace:{ns.id}": {"record": ns.record, "folder": ns.dir.name}})
            return ns

    def delete_namespace(self, ident: str) -> dict:
        with self._lock:
            ns = self.namespace(ident)
            self.table.put({f"namespace:{ns.id}": None})
            shutil.rmtree(ns.dir, ignore_errors=True)
            self.plane.drop(ns.id)
            self.state_plane.drop(f"ns-{ns.id}")
            del self._ns[ns.id]
            return ns.record
