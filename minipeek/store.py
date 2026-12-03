"""Local storage: one directory per namespace, Parquet for rows, JSON for configuration.

    <root>/<namespace_name>/
        namespace.json             the namespace record
        resources.json             buckets, collections, retrievers, taxonomies, clusters (their configs)
        buckets/<bucket>.parquet   one row per object
        collections/<coll>.parquet one row per document, vectors included
        manifest.yaml              the last manifest applied, as applied

Rows follow MVS's collections-as-SQL-tables row contract (see _write_rows), so a collection file has the columns
a SQL engine reading that MVS collection sees. Any Parquet reader (pandas, DuckDB, Polars) opens the files directly.
"""

from __future__ import annotations

import json
import os
import secrets
import threading
from pathlib import Path
from typing import Any, Iterable

import pyarrow as pa
import pyarrow.parquet as pq

RESOURCE_KINDS = ("buckets", "collections", "retrievers", "taxonomies", "clusters")
PREFIX = {"namespaces": "ns", "buckets": "bkt", "collections": "col", "retrievers": "ret", "taxonomies": "tax",
          "clusters": "clu", "objects": "obj", "documents": "doc", "batches": "btch", "executions": "exe"}
NAME_FIELD = {"buckets": "bucket_name", "collections": "collection_name", "retrievers": "retriever_name",
              "taxonomies": "taxonomy_name", "clusters": "cluster_name"}
ID_FIELD = {"buckets": "bucket_id", "collections": "collection_id", "retrievers": "retriever_id",
            "taxonomies": "taxonomy_id", "clusters": "cluster_id"}
IDENTITY = {"collections": ("document_id", "collection_id"), "buckets": ("object_id", "bucket_id")}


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
FORMAT = "minipeek-tables/1"


def _exact(vals: list) -> pa.Array | None:
    """The values as one Arrow column, only if they read back exactly as written."""
    try:
        arr = pa.array(vals)
    except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError, OverflowError):
        return None
    if pa.types.is_null(arr.type):
        return None
    return arr if arr.to_pylist() == vals else None


def _drop_none(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _drop_none(v) for k, v in x.items() if v is not None}
    if isinstance(x, list):
        return [_drop_none(v) for v in x]
    return x


def _write_rows(path: Path, rows: list[dict], kind: str = "collections") -> None:
    """Rows to Parquet in the row contract MVS uses to expose a collection as a SQL table: identity columns, one column per top-level customer field, `metadata` as JSON, `_internal` as a
    struct, `_vectors` as a struct of one list<float32> per vector index, and `_extra`, a JSON object holding any
    value its column can't hold exactly. A reader without minipeek sees the same columns MVS's SQL surface serves."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    ident = IDENTITY[kind]
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys and k not in ident and k not in ("metadata", "_internal", "_vectors", "_extra"):
                keys.append(k)
    cols: dict[str, pa.Array] = {}
    extra: list[dict] = [{} for _ in rows]
    for c in ident:
        cols[c] = pa.array([str(r.get(c)) if r.get(c) is not None else None for r in rows], pa.string())
    for k in keys:
        present = [k in r for r in rows]
        vals = [r.get(k) for r in rows]
        # a null in a column means "absent"; a field someone set to null is kept exactly in _extra
        arr = None if any(p and v is None for v, p in zip(vals, present)) else _exact(vals)
        if arr is None:
            for i, r in enumerate(rows):
                if k in r:
                    extra[i][k] = r[k]
        else:
            cols[k] = arr
    cols["metadata"] = pa.array([json.dumps(r["metadata"], default=str) if "metadata" in r else None for r in rows],
                                pa.string())
    internals = [_drop_none(r.get("_internal") or {}) for r in rows]
    try:  # a struct whose keys differ by row; a key a row lacks reads back null, and nulls are dropped on read
        arr = pa.array(internals) if any(internals) else None
        if arr is not None and [_drop_none(x) for x in arr.to_pylist()] != internals:
            arr = None
    except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError):
        arr = None
    if arr is None:
        cols["_internal"] = pa.array([json.dumps(x, default=str) for x in internals], pa.string())
    else:
        cols["_internal"] = arr
    vec_names = sorted({k for r in rows for k in (r.get("_vectors") or {})})
    if vec_names:
        fields = [pa.field(v, pa.list_(pa.float32())) for v in vec_names]
        def plain(x):
            return x.tolist() if hasattr(x, "tolist") else x

        cols["_vectors"] = pa.array([{v: plain((r.get("_vectors") or {}).get(v)) for v in vec_names} for r in rows],
                                    pa.struct(fields))
    cols["_extra"] = pa.array([json.dumps(e, default=str) if e else None for e in extra], pa.string())
    table = pa.table(cols)
    table = table.replace_schema_metadata({b"format": FORMAT.encode(), b"kind": kind.encode()})
    pq.write_table(table, tmp)
    os.replace(tmp, path)


def _as_matrix(la: pa.Array) -> list:
    """A list<float> column as one float32 matrix, rows handed out as views (about 1 KB per 256-d vector instead of
    8 KB as Python floats). Rows with no vector are None; ragged or nested rows fall back to Python lists."""
    import numpy as np

    n = len(la)
    valid = la.is_valid().to_numpy(zero_copy_only=False)
    offs = la.offsets.to_numpy()
    lens = np.diff(offs)
    dims = set(lens[valid].tolist())
    if len(dims) == 1 and pa.types.is_floating(la.type.value_type):
        d = dims.pop()
        flat = la.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        out: list = [None] * n
        for i in range(n):
            if valid[i]:
                out[i] = flat[offs[i]: offs[i] + d]
        return out
    return [x for x in la.to_pylist()]


def _read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    t = pq.read_table(path)
    rows = []
    vecs: dict[str, Any] = {}
    if "_vectors" in t.column_names:
        col = t.column("_vectors").combine_chunks()
        for fi in range(col.type.num_fields):
            name, la = col.type.field(fi).name, col.field(fi)
            vecs[name] = _as_matrix(la)
    data = {n: (t.column(n).to_pylist() if n != "_vectors" else None) for n in t.column_names}
    for i in range(t.num_rows):
        r: dict[str, Any] = {}
        for n, vals in data.items():
            v = vals[i] if vals is not None else None
            if n == "_extra":
                if v:
                    r.update(json.loads(v))
            elif n == "metadata":
                if v is not None:
                    r["metadata"] = json.loads(v)
            elif n == "_internal":
                v = json.loads(v) if isinstance(v, str) else _drop_none(v or {})
                if v:
                    r["_internal"] = v
            elif n == "_vectors":
                vv = {k: m[i] for k, m in vecs.items() if m[i] is not None}
                if vv:
                    r["_vectors"] = vv
            elif v is not None:
                r[n] = v
        rows.append(r)
    return rows


class Namespace:
    """One namespace on disk. Rows are cached in memory and written through on every change."""

    def __init__(self, root: Path, record: dict):
        self.dir = root
        self.record = record
        self._lock = threading.RLock()
        self._resources: dict[str, dict[str, dict]] = {k: {} for k in RESOURCE_KINDS}
        self._rows: dict[tuple[str, str], list[dict]] = {}
        self._row_mtime: dict[tuple[str, str], int | None] = {}
        self.state = self.dir / ".minipeek"
        res = self.state / "resources.json"
        if res.exists():
            loaded = json.loads(res.read_text())
            for k in RESOURCE_KINDS:
                self._resources[k] = loaded.get(k, {})
        self.batches: dict[str, dict] = json.loads((self.state / "batches.json").read_text()) if (self.state / "batches.json").exists() else {}

    @property
    def id(self) -> str:
        return self.record["namespace_id"]

    @property
    def name(self) -> str:
        return self.record["namespace_name"]

    # ---- configs -------------------------------------------------------------------------------------------
    def _save_resources(self) -> None:
        self.state.mkdir(parents=True, exist_ok=True)
        tmp = self.state / "resources.json.tmp"
        tmp.write_text(json.dumps(self._resources, indent=1, default=str))
        os.replace(tmp, self.state / "resources.json")
        (self.state / "batches.json").write_text(json.dumps(self.batches, indent=1, default=str))
        self._res_mtime = (self.state / "resources.json").stat().st_mtime_ns

    def save(self) -> None:
        with self._lock:
            self._save_resources()

    def refresh(self) -> None:
        """Read again what another process (an MCP agent, the CLI) wrote since this process last looked."""
        res = self.state / "resources.json"
        try:
            m = res.stat().st_mtime_ns
        except FileNotFoundError:
            return
        if m != getattr(self, "_res_mtime", None):
            with self._lock:
                loaded = json.loads(res.read_text())
                for k in RESOURCE_KINDS:
                    self._resources[k] = loaded.get(k, {})
                b = self.state / "batches.json"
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
            del self._resources[kind][r[ID_FIELD[kind]]]
            if kind in ("buckets", "collections"):
                p = self._path(kind, r[ID_FIELD[kind]])
                p.unlink(missing_ok=True)
                self._rows.pop((kind, r[ID_FIELD[kind]]), None)
            self._save_resources()
            return r

    # ---- rows (objects of a bucket, documents of a collection) -------------------------------------------------
    def _path(self, kind: str, rid: str) -> Path:
        r = self._resources[kind][rid]
        # collections are the dataset's docs/ tables; bucket objects are minipeek's own state (assets.parquet is
        # their layer-1 view)
        base = self.state / kind
        return base / f"{r[NAME_FIELD[kind]]}.parquet"

    def rows(self, kind: str, ident: str) -> list[dict]:
        r = self.get(kind, ident)
        key = (kind, r[ID_FIELD[kind]])
        with self._lock:
            p = self._path(kind, key[1])
            m = p.stat().st_mtime_ns if p.exists() else None
            if key not in self._rows or self._row_mtime.get(key) != m:
                self._rows[key] = _read_rows(p)
                self._row_mtime[key] = m
            return self._rows[key]

    def write_rows(self, kind: str, ident: str, rows: Iterable[dict]) -> None:
        r = self.get(kind, ident)
        key = (kind, r[ID_FIELD[kind]])
        with self._lock:
            rows = list(rows)
            self._rows[key] = rows
            p = self._path(kind, key[1])
            _write_rows(p, rows, kind)
            self._row_mtime[key] = p.stat().st_mtime_ns

    def upsert_rows(self, kind: str, ident: str, new: list[dict], key_field: str) -> None:
        with self._lock:
            have = {x[key_field]: i for i, x in enumerate(self.rows(kind, ident))}
            rows = list(self.rows(kind, ident))
            for n in new:
                if n[key_field] in have:
                    rows[have[n[key_field]]] = n
                else:
                    have[n[key_field]] = len(rows)
                    rows.append(n)
            self.write_rows(kind, ident, rows)

    def all_documents(self) -> list[dict]:
        out = []
        for c in self.list("collections"):
            out.extend(self.rows("collections", c["collection_id"]))
        return out


class Store:
    """Every namespace under one root directory (MINIPEEK_HOME, default ~/.minipeek)."""

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root or os.environ.get("MINIPEEK_HOME") or Path.home() / ".minipeek").resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        from . import events

        events.bind(self.root)
        self._ns: dict[str, Namespace] = {}
        self._lock = threading.RLock()
        self.rescan()

    def namespaces(self) -> list[Namespace]:
        self.rescan()
        return list(self._ns.values())

    def rescan(self) -> None:
        for d in sorted(p for p in self.root.iterdir() if p.is_dir()):
            f = d / ".minipeek" / "namespace.json"
            if f.exists():
                rec = json.loads(f.read_text())
                if rec["namespace_id"] not in self._ns:
                    self._ns[rec["namespace_id"]] = Namespace(d, rec)
        for nid in [k for k, n in self._ns.items() if not (n.state / "namespace.json").exists()]:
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
            record.setdefault("namespace_id", new_id("namespaces"))
            d = self.root / name
            (d / ".minipeek").mkdir(parents=True, exist_ok=True)
            (d / ".minipeek" / "namespace.json").write_text(json.dumps(record, indent=1, default=str))
            ns = Namespace(d, record)
            ns.save()
            self._ns[record["namespace_id"]] = ns
            return ns

    def update_namespace(self, ns: Namespace, fields: dict) -> Namespace:
        with self._lock:
            ns.record.update({k: v for k, v in fields.items() if k not in ("namespace_id",)})
            (ns.state / "namespace.json").write_text(json.dumps(ns.record, indent=1, default=str))
            return ns

    def delete_namespace(self, ident: str) -> dict:
        import shutil

        with self._lock:
            ns = self.namespace(ident)
            shutil.rmtree(ns.dir)
            del self._ns[ns.id]
            return ns.record
