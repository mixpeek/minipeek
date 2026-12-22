"""The .mvs format: namespaces as MVS v2 prefixes, written and read here byte for byte.

minipeek keeps every namespace's documents the way Mixpeek's vector store keeps them: an MVS v2 namespace prefix
(format spec: https://github.com/mixpeek/mvs-format; Mixpeek docs: https://docs.mixpeek.com/vector-store/storage-format).

    <root>/ns/<namespace_id>/
        exists.json             {"format": 1, "created_by": "minipeek <version>"}, created once
        wal/<desc(n)>.wal       one commit object per write, created once, never changed

A commit object is the v2 WAL commit (`MVS2WAL1`, version 1): a 64-byte header, the op frames (raw, or zstd when
longer than 64 KiB), a 16-byte footer holding the xxh3-64 of everything before it. Each op frame is a CRC-32'd kind
byte and a msgpack payload, positional, as Mixpeek's shard writes it:

    1 Upsert          [id, [[vector_name, {"Dense": f32 LE bytes}], ...], JSON payload bytes]
    2 Patch           [id, JSON object bytes, [unset path, ...]]
    3 Delete          [id]
    4 DeleteByFilter  [filter JSON bytes]
    5 DeleteNamespace (no payload)

`desc(n)` is u64::MAX - n as 20 digits, so a directory listing sorts newest first. Commit numbers are dense from 1.

A namespace with commits and no generation is a complete v2 namespace: a reader answers from the generation (none)
plus the WAL tail (all of it). Mixpeek's compactor folds the tail into a generation when the prefix is served by it.
Locally, a commit is created with link(2), which refuses an existing name, so two processes can't both claim one
number (the create-only put the format asks of its store).
"""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path
from typing import Iterator


# The codec is mvs-format's own (github.com/mixpeek/mvs-format, python/mvs/wal.py), a pinned dependency loaded
# through fmt.lib(), so minipeek, Mixpeek's collection export and the open format encode commits with one
# implementation and a new format release reaches minipeek by bumping the pin.
from .fmt import wal as _wal  # noqa: E402

_W = _wal()
CRC_FLAG, FOOTER, HEADER, KIND_OF, KINDS, MAGIC, MAX_OPS, RAW_LIMIT, U64, VERSION, ZSTD = (
    _W.CRC_FLAG, _W.FOOTER, _W.HEADER, _W.KIND_OF, _W.KINDS, _W.MAGIC, _W.MAX_OPS, _W.RAW_LIMIT, _W.U64, _W.VERSION,
    _W.ZSTD)
MvsError, decode_commit, decode_op, desc, encode_commit, encode_op, _json_bytes, undesc = (
    _W.MvsError, _W.decode_commit, _W.decode_op, _W.desc, _W.encode_commit, _W.encode_op, _W.json_bytes, _W.undesc)

CALLS = 2
class FormatError(MvsError):
    """A refusal of the plane here (a gap in the commit numbers, a taken number). The codec's own refusals are
    MvsError, its parent, with the spec's refusal code."""

    def __init__(self, message: str, code: str = "Invalid"):
        super().__init__(code, message)


def valid_namespace_id(ns: str) -> bool:
    return 1 <= len(ns) <= 128 and all(c.isalnum() and c.isascii() or c in "_-" for c in ns)


# ---- ops ------------------------------------------------------------------------------------------------------------



class Plane:
    """A directory holding MVS v2 namespaces at ns/<id>/, the layout a bucket prefix holds."""

    def __init__(self, root: str | Path, created_by: str = "minipeek"):
        self.root = Path(root)
        self.created_by = created_by
        self.writer = secrets.token_bytes(16)

    def prefix(self, ns: str) -> Path:
        if not valid_namespace_id(ns):
            raise FormatError(f"namespace id {ns!r} is outside [A-Za-z0-9_-]{{1,128}}")
        return self.root / "ns" / ns

    def create(self, ns: str) -> None:
        p = self.prefix(ns)
        (p / "wal").mkdir(parents=True, exist_ok=True)
        _create_only(p / "exists.json", json.dumps({"format": 1, "created_by": self.created_by}).encode(), quiet=True)

    def exists(self, ns: str) -> bool:
        return (self.prefix(ns) / "exists.json").exists()

    def namespaces(self) -> list[str]:
        d = self.root / "ns"
        return sorted(p.name for p in d.iterdir() if (p / "exists.json").exists()) if d.is_dir() else []

    def head(self, ns: str) -> int:
        """The newest commit number, 0 when none: the first parseable name in byte order."""
        d = self.prefix(ns) / "wal"
        if not d.is_dir():
            return 0
        for name in sorted(os.listdir(d)):
            n = undesc(name) if name.endswith(".wal") else None
            if n is not None:
                return n
        return 0

    def read(self, ns: str, after: int = 0) -> Iterator[dict]:
        """The commits above `after`, oldest first. A gap is refused: a missing commit is never read as none."""
        d = self.prefix(ns) / "wal"
        if not d.is_dir():
            return
        nums = sorted(n for n in (undesc(x) for x in os.listdir(d) if x.endswith(".wal")) if n is not None and n > after)
        for want, n in enumerate(nums, start=after + 1):
            if n != want:
                raise FormatError(f"namespace {ns}: commit {want} is missing below {n}")
            yield decode_commit((d / f"{desc(n)}.wal").read_bytes(), expect=n)

    def commit(self, ns: str, ops: list[tuple]) -> int:
        """Append one commit and return its number. Another writer taking the number first moves this one to the next."""
        if not ops:
            return self.head(ns)
        d = self.prefix(ns) / "wal"
        if not (self.prefix(ns) / "exists.json").exists():
            self.create(ns)
        for _ in range(64):
            n = self.head(ns) + 1
            if _create_only(d / f"{desc(n)}.wal", encode_commit(n, ops, self.writer)):
                return n
        raise FormatError(f"namespace {ns}: could not claim a commit number after 64 tries")

    def commit_at(self, ns: str, n: int, ops: list[tuple]) -> bool:
        """Create commit `n` only if no writer has: False when the number is taken. A writer that read up to n - 1
        and wins n knows nothing came between (a compare-and-set on the head)."""
        if not (self.prefix(ns) / "exists.json").exists():
            self.create(ns)
        if n > 1 and not (self.prefix(ns) / "wal" / f"{desc(n - 1)}.wal").exists():
            raise FormatError(f"namespace {ns}: commit {n - 1} is missing below {n}")
        return _create_only(self.prefix(ns) / "wal" / f"{desc(n)}.wal", encode_commit(n, ops, self.writer))

    def drop(self, ns: str) -> None:
        import shutil

        shutil.rmtree(self.prefix(ns), ignore_errors=True)


def _create_only(path: Path, data: bytes, quiet: bool = False) -> bool:
    """Write `path` only if it is absent, all bytes or nothing: write a temp file, then link(2) it into place."""
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)
        return True
    except FileExistsError:
        if quiet:
            return False
        return False
    finally:
        tmp.unlink(missing_ok=True)


def apply(rows: dict[str, dict], op: tuple) -> None:
    """Fold one op into {id: {"payload": ..., "vectors": ...}}, as the format defines each op."""
    k = op[0]
    if k == "upsert":
        pid, vecs, pay = op[1], op[2], op[3]
        prev = rows.get(pid)
        merged = dict(prev["vectors"]) if prev else {}
        merged.update(vecs)
        rows[pid] = {"payload": pay, "vectors": merged}
    elif k == "patch":
        r = rows.get(op[1])
        if r is not None:
            p = dict(r["payload"])
            p.update(op[2])
            for path in op[3]:
                _unset(p, path)
            r["payload"] = p
    elif k == "delete":
        rows.pop(op[1], None)
    elif k == "delete_by_filter":
        from .filters import matches

        for pid in [i for i, r in rows.items() if matches(r["payload"], op[1])]:
            del rows[pid]
    elif k == "delete_namespace":
        rows.clear()


def _unset(d: dict, path: str) -> None:
    parts = path.split(".")
    for p in parts[:-1]:
        d = d.get(p)
        if not isinstance(d, dict):
            return
    d.pop(parts[-1], None)
