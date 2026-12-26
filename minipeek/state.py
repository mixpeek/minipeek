"""minipeek's own state, kept in the MVS format like the documents.

A state table is a keyed set of JSON rows. Each table is an MVS v2 namespace in a plane of its own, beside the
documents' plane, so a state table never shows up as a data namespace:

    <store>/mvs/ns/<namespace_id>/      the documents (store.py)
    <store>/state/ns/<table>/           minipeek's state, one MVS namespace per table
        exists.json
        wal/<desc(n)>.wal               one commit per write: upserts and deletes of rows

A row is one MVS point: the row id is the point id, the row is the JSON payload, and a row may carry named vectors
(model weights, say). One `put` is one commit, so rows that change together change together: a reader sees all of
them or none. The tables are:

    store                   namespace:<id>                     a namespace's record
    ns-<namespace_id>       resource:<kind>:<id>, batch:<id>   a namespace's buckets, collections, ... and batches
                            upload:<id>, adapter:<bucket_id>   uploads and source adapter state
                            taxonomy_run:<run_id>              taxonomy analytics runs
    trials                  trial:<dataset>:<n>                the trial log of `minipeek measure`
    keys                    key:<dataset>@<version>            when an answer key was frozen and first tried
    revisions               revision:<namespace>:<n>           every applied manifest
    experiments             experiment:<id>                    explore and extractor trial reports
    choices                 run:<id>, lock:<id>, trial:<hash>  `minipeek choose`: each run, its one writer, each trial
                            heldout:<id>:<dataset>@<version>   by its inputs, and the one held-out read

Nothing here is private to minipeek: these are plain MVS v2 namespaces, so the mvs-format project's reader (and
Mixpeek's) reads <store>/state the way it reads any plane. `minipeek inspect` prints them.

Two processes may write one table. The commit numbers serialize them: a commit is created with link(2) at the number
after the head this writer has read, and a writer that loses the number reads the new commits and tries again. So
`update(fn)` is a compare-and-set: fn sees every commit before the one it writes.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Callable, Iterator

from . import mvs


def home(root: str | Path | None = None) -> Path:
    """The store directory: `root`, else MINIPEEK_HOME, else ~/.minipeek (as Store resolves it)."""
    return Path(root or os.environ.get("MINIPEEK_HOME") or Path.home() / ".minipeek").resolve()


def plane(root: str | Path | None = None) -> mvs.Plane:
    from . import __version__

    return mvs.Plane(home(root) / "state", created_by=f"minipeek {__version__}")


class Table:
    """One state table: rows {id: payload} (and optional vectors) in an MVS namespace, cached in memory."""

    def __init__(self, plane: mvs.Plane, table_id: str):
        plane.prefix(table_id)  # refuses an id the format can't name
        self.plane, self.id = plane, table_id
        self._lock = threading.RLock()
        self._reset()

    def _reset(self) -> None:
        self.head = 0
        self._mtime: int | None = None
        self._rows: dict[str, dict] = {}  # id -> {"payload", "vectors", "commit"}
        self._fp: dict[str, bytes] = {}  # id -> the payload's committed JSON bytes
        self._touched: set[str] = set()  # ids that other writers' commits changed, until take_touched()

    # ---- reading ----------------------------------------------------------------------------------------------
    def refresh(self) -> bool:
        """Read the commits after the last head. True when there were any. An unchanged table costs one stat: the
        wal directory's mtime moves whenever a commit is created."""
        with self._lock:
            wal = self.plane.prefix(self.id) / "wal"
            try:
                m = wal.stat().st_mtime_ns
            except FileNotFoundError:
                m = None
            if m is not None and m == self._mtime:
                return False
            head = self.plane.head(self.id) if m is not None else 0
            if head < self.head:  # the table was dropped and written again: read it from the start
                touched = set(self._rows) | self._touched
                self._reset()
                self._touched = touched
            moved = False
            if head > self.head:
                for c in self.plane.replay(self.id, after=self.head):
                    self._fold(c["commit"], c["ops"], own=False, row_commits=c.get("row_commits"))
                    self.head = c["commit"]
                    moved = True
            self._mtime = m
            return moved

    def _fold(self, n: int, ops: list[tuple], own: bool, row_commits: list[int] | None = None) -> None:
        """`row_commits`: a checkpoint's commit for each of its upserts (mvs.Plane.replay)."""
        for i, op in enumerate(ops):
            k = op[0]
            if k == "upsert":
                pid, vecs = op[1], op[2]
                prev = self._rows.get(pid)
                merged = {**(prev["vectors"] if prev else {}), **(vecs or {})}
                b = op[4] if len(op) > 4 else mvs._json_bytes(op[3])
                at = row_commits[i] if row_commits else n
                self._rows[pid] = {"payload": json.loads(b), "vectors": merged, "commit": at}
                self._fp[pid] = b
                if not own:
                    self._touched.add(pid)
            elif k == "delete":
                self._rows.pop(op[1], None)
                self._fp.pop(op[1], None)
                if not own:
                    self._touched.add(op[1])
            else:  # patch, delete_by_filter, delete_namespace: minipeek doesn't write them; fold as the format says
                before = set(self._rows)
                rows = {i: {"payload": r["payload"], "vectors": r["vectors"]} for i, r in self._rows.items()}
                mvs.apply(rows, op)
                self._rows = {i: {**r, "commit": n} for i, r in rows.items()}
                self._fp = {i: mvs._json_bytes(r["payload"]) for i, r in self._rows.items()}
                self._touched |= before | set(self._rows)

    def get(self, row_id: str, default: Any = None) -> Any:
        """The row's payload, or `default`."""
        self.refresh()
        r = self._rows.get(row_id)
        return default if r is None else r["payload"]

    def rows(self, prefix: str = "") -> dict[str, Any]:
        """{id: payload} of every row (whose id starts with `prefix`), in the order they were first written."""
        self.refresh()
        return {i: r["payload"] for i, r in self._rows.items() if i.startswith(prefix)}

    def vectors(self, row_id: str) -> dict:
        self.refresh()
        r = self._rows.get(row_id)
        return dict(r["vectors"]) if r else {}

    def commit_of(self, row_id: str) -> int | None:
        """The commit that last wrote the row."""
        r = self._rows.get(row_id)
        return r["commit"] if r else None

    def fingerprint(self, row_id: str) -> bytes | None:
        """The row's committed JSON bytes, as this process last read them (no refresh)."""
        return self._fp.get(row_id)

    def take_touched(self) -> set[str]:
        """The ids other writers changed since the last call."""
        with self._lock:
            t, self._touched = self._touched, set()
            return t

    def __len__(self) -> int:
        self.refresh()
        return len(self._rows)

    def __iter__(self) -> Iterator[str]:
        return iter(self.rows())

    # ---- writing ----------------------------------------------------------------------------------------------
    def _ops(self, changes: dict[str, Any], vectors: dict[str, dict] | None) -> list[tuple]:
        ops: list[tuple] = []
        vectors = vectors or {}
        for rid, payload in changes.items():
            rid = str(rid)
            if payload is None:
                if rid in self._rows:
                    ops.append(("delete", rid))
                continue
            if not isinstance(payload, dict):
                raise TypeError(f"row {rid}: a row is a JSON object, not {type(payload).__name__}")
            b = mvs._json_bytes(payload)
            vecs = {k: v for k, v in (vectors.get(rid) or {}).items() if v is not None}
            if b == self._fp.get(rid) and not vecs:
                continue
            ops.append(("upsert", rid, vecs, payload, b))
        return ops

    def update(self, fn: Callable[["Table"], dict[str, Any]], vectors: Callable[["Table"], dict] | None = None) -> int:
        """Commit what fn(table) returns, {id: payload, or None to delete}, as one commit, and return its number (the
        head when nothing changed). fn sees every commit before the one written: when another writer takes the
        number first, the table reads it and fn runs again."""
        with self._lock:
            for _ in range(64):
                self.refresh()
                changes = fn(self)
                ops = self._ops(changes, vectors(self) if vectors else None)
                if not ops:
                    return self.head
                n = self.head + 1
                if self.plane.commit_at(self.id, n, ops):
                    self._fold(n, ops, own=True)
                    self.head = n
                    # read the directory again next time: a commit another writer made after ours moves the mtime
                    # too, and a stat taken now would hide it
                    self._mtime = None
                    return n
                self._mtime = None
            raise mvs.FormatError(f"table {self.id}: could not claim a commit number after 64 tries")

    def put(self, changes: dict[str, Any], vectors: dict[str, dict] | None = None) -> int:
        """Upsert and delete rows in ONE commit: {id: payload, or None to delete}. Unchanged rows are not written.
        `vectors` gives a row named vectors: {id: {name: [floats]}}."""
        return self.update(lambda _t: changes, (lambda _t: vectors) if vectors else None)

    def drop(self) -> None:
        with self._lock:
            self.plane.drop(self.id)
            self._reset()


# ---- one Table object per (store, table) in a process, so reads stay incremental ----------------------------------
_open: dict[tuple[str, str], Table] = {}
_migrated: set[tuple[str, str]] = set()
_open_lock = threading.Lock()


def table(root: str | Path | None, table_id: str, migrate: Callable[[Table, Path], None] | None = None) -> Table:
    """The store's table `table_id`. `migrate(table, store_root)` runs once per process the first time the table is
    opened: it imports what an older minipeek kept in files."""
    r = home(root)
    k = (str(r), table_id)
    with _open_lock:
        t = _open.get(k)
        if t is None:
            t = _open[k] = Table(plane(r), table_id)
    if migrate is not None and k not in _migrated:
        with _open_lock:
            first = k not in _migrated
            _migrated.add(k)
        if first:
            migrate(t, r)
    return t


def mark_imported(path: Path) -> None:
    """An imported file is renamed to <name>.imported, never deleted. Another process may have renamed it first."""
    try:
        os.replace(path, path.with_name(path.name + ".imported"))
    except FileNotFoundError:
        pass


def import_rows(t: Table, rows: dict[str, dict]) -> int:
    """Add rows the table does not have yet, in one commit (two processes importing at once write them once)."""
    return t.update(lambda tb: {i: p for i, p in rows.items() if tb.get(i) is None})


# ---- inspect ------------------------------------------------------------------------------------------------------
def _vector_info(vecs: dict, raw: bool) -> dict:
    import numpy as np

    out = {}
    for name, v in vecs.items():
        if isinstance(v, dict) and "indices" in v:
            out[name] = ({"indices": [int(i) for i in v["indices"]], "values": np.asarray(v["values"]).tolist()} if raw
                         else {"sparse": len(v["indices"])})
        else:
            a = np.asarray(v)
            out[name] = a.tolist() if raw else (list(a.shape) if a.ndim > 1 else int(a.shape[0]))
    return out


def listing(root: str | Path | None = None) -> list[dict]:
    """Every state table and data namespace in a store: kind, id, name, rows, head."""
    r = home(root)
    out = []
    sp = plane(r)
    for tid in sp.namespaces():
        t = Table(sp, tid)
        out.append({"kind": "state", "id": tid, "name": tid, "rows": len(t), "head": t.head})
    names = {}
    st = Table(sp, "store") if sp.exists("store") else None
    for rid, p in (st.rows("namespace:") if st else {}).items():
        names[rid.split(":", 1)[1]] = (p.get("record") or {}).get("namespace_name")
    dp = mvs.Plane(r / "mvs")
    for nid in dp.namespaces():
        t = Table(dp, nid)
        out.append({"kind": "data", "id": nid, "name": names.get(nid) or nid, "rows": len(t), "head": t.head})
    return out


def rows_of(root: str | Path | None, name: str, vectors: bool = False) -> Iterator[dict]:
    """A state table's or data namespace's rows (by table id, namespace id or namespace name) as dicts:
    {id, commit, payload, vectors}. Vectors are their lengths unless `vectors`."""
    r = home(root)
    found = next((x for x in listing(r) if name in (x["id"], x["name"])), None)
    if found is None:
        raise KeyError(f"no state table or namespace named {name!r}")
    p = plane(r) if found["kind"] == "state" else mvs.Plane(r / "mvs")
    t = Table(p, found["id"])
    for rid, payload in t.rows().items():
        yield {"id": rid, "commit": t.commit_of(rid), "payload": payload, "vectors": _vector_info(t.vectors(rid), vectors)}
