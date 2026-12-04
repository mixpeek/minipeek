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
import struct
import time
import zlib
from pathlib import Path
from typing import Any, Iterator

import msgpack
import numpy as np
import xxhash

MAGIC = b"MVS2WAL1"
VERSION = 1
HEADER = struct.Struct("<8sHHQ16sQQIQ")  # magic, version, flags, commit, writer, nonce, created_ms, op count, body len
FOOTER = 16
CRC_FLAG = 0x8000_0000
ZSTD, CALLS = 1, 2
RAW_LIMIT = 65_536
U64 = (1 << 64) - 1
KINDS = {1: "upsert", 2: "patch", 3: "delete", 4: "delete_by_filter", 5: "delete_namespace"}
KIND_OF = {v: k for k, v in KINDS.items()}
MAX_OPS = (1 << 24) - 1


class FormatError(ValueError):
    pass


def desc(n: int) -> str:
    return f"{U64 - n:020d}"


def undesc(name: str) -> int | None:
    stem = name[:-4] if name.endswith(".wal") else name.removesuffix(".json")
    if len(stem) != 20 or not stem.isdigit() or int(stem) > U64:
        return None
    return U64 - int(stem)


def valid_namespace_id(ns: str) -> bool:
    return 1 <= len(ns) <= 128 and all(c.isalnum() and c.isascii() or c in "_-" for c in ns)


# ---- ops ------------------------------------------------------------------------------------------------------------

def _json_bytes(v: Any) -> bytes:
    """JSON as the shard's serde_json writes it: compact, UTF-8, object keys sorted."""
    return json.dumps(v, separators=(",", ":"), ensure_ascii=False, sort_keys=True, default=_json_default).encode()


def _json_default(x: Any) -> Any:
    if hasattr(x, "tolist"):
        return x.tolist()
    return str(x)


def _f32(v: Any) -> bytes:
    return np.ascontiguousarray(v, dtype="<f4").tobytes()


def _wire_vec(v: Any) -> dict:
    if isinstance(v, dict) and "indices" in v:  # sparse
        return {"Sparse": [[int(i) for i in v["indices"]], _f32(v["values"])]}
    a = np.asarray(v, dtype=np.float32)
    if a.ndim == 2:  # multi-vector: one row per token
        return {"Multi": [_f32(t) for t in a]}
    return {"Dense": _f32(a)}


def encode_op(op: tuple) -> tuple[int, bytes]:
    """("upsert", id, {name: vector}, payload[, payload JSON bytes]) | ("patch", id, set, unset) | ("delete", id)
    | ("delete_by_filter", filter) | ("delete_namespace",)  ->  (kind byte, msgpack payload)"""
    k = op[0]
    if k == "upsert":
        pid, vectors, payload = op[1], op[2], op[3]
        vecs = [[name, _wire_vec(v)] for name, v in (vectors or {}).items() if v is not None]
        body = [str(pid), vecs, op[4] if len(op) > 4 else _json_bytes(payload)]
    elif k == "patch":
        body = [str(op[1]), _json_bytes(op[2]), list(op[3])]
    elif k == "delete":
        body = [str(op[1])]
    elif k == "delete_by_filter":
        body = [_json_bytes(op[1])]
    elif k == "delete_namespace":
        return 5, b""
    else:
        raise FormatError(f"unknown op {k!r}")
    return KIND_OF[k], msgpack.packb(body, use_bin_type=True)


def _vec(w: dict) -> Any:
    (tag, v), = w.items()
    if tag == "Dense":
        return np.frombuffer(v, dtype="<f4")
    if tag == "Sparse":
        return {"indices": list(v[0]), "values": np.frombuffer(v[1], dtype="<f4")}
    if tag == "Multi":
        return np.stack([np.frombuffer(t, dtype="<f4") for t in v]) if v else np.zeros((0, 0), np.float32)
    raise FormatError(f"unknown vector kind {tag!r}")


def decode_op(kind: int, payload: bytes) -> tuple:
    if kind not in KINDS:
        raise FormatError(f"op kind {kind} is not one of 1 to 5")
    if kind == 5:
        return ("delete_namespace",)
    b = msgpack.unpackb(payload, raw=False)
    if kind == 1:
        pid, vecs, pay = b
        return ("upsert", pid, {name: _vec(w) for name, w in vecs}, json.loads(pay), bytes(pay))
    if kind == 2:
        return ("patch", b[0], json.loads(b[1]), list(b[2]))
    if kind == 3:
        return ("delete", b[0])
    return ("delete_by_filter", json.loads(b[0]))


# ---- commit objects -------------------------------------------------------------------------------------------------

def encode_commit(n: int, ops: list[tuple], writer: bytes, created_ms: int | None = None, nonce: int | None = None) -> bytes:
    if n < 1:
        raise FormatError("commit numbers start at 1")
    if len(ops) > MAX_OPS:
        raise FormatError(f"{len(ops)} ops in one commit; the format allows {MAX_OPS}")
    frames = bytearray()
    for op in ops:
        kind, payload = encode_op(op)
        frame = bytes([kind]) + payload
        frames += struct.pack("<II", len(frame) | CRC_FLAG, zlib.crc32(frame) & 0xFFFFFFFF) + frame
    flags = 0
    stored = bytes(frames)
    if len(stored) > RAW_LIMIT:
        import zstandard

        stored = zstandard.ZstdCompressor(level=1).compress(stored)
        flags |= ZSTD
    head = HEADER.pack(MAGIC, VERSION, flags, n, writer, secrets.randbits(64) if nonce is None else nonce,
                       int(time.time() * 1000) if created_ms is None else created_ms, len(ops), len(stored))
    body = head + stored
    return body + struct.pack("<Q", xxhash.xxh3_64_intdigest(body)) + MAGIC


def decode_commit(data: bytes, expect: int | None = None) -> dict:
    """A commit object's header and ops, after every check a v2 reader makes (spec A.3.3.1)."""
    if len(data) < HEADER.size + FOOTER:
        raise FormatError(f"commit object of {len(data)} bytes")
    if data[:8] != MAGIC or data[-8:] != MAGIC:
        raise FormatError("bad commit magic")
    magic, version, flags, n, writer, nonce, created, count, blen = HEADER.unpack_from(data)
    if version != VERSION:
        raise FormatError(f"commit object version {version}")
    end = len(data) - FOOTER
    if xxhash.xxh3_64_intdigest(data[:end]) != struct.unpack_from("<Q", data, end)[0]:
        raise FormatError("commit object digest mismatch")
    if HEADER.size + blen != end:
        raise FormatError("commit body length disagrees with the object")
    stored = data[HEADER.size:end]
    if flags & ZSTD:
        import io

        import zstandard

        body = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(stored), read_across_frames=True).read()
    else:
        body = stored
    ops, at = [], 0
    for i in range(count):
        if at + 8 > len(body):
            raise FormatError(f"commit {n}: frame {i} header truncated")
        raw, crc = struct.unpack_from("<II", body, at)
        if not raw & CRC_FLAG:
            raise FormatError(f"commit {n}: frame {i} has no CRC")
        ln = raw & ~CRC_FLAG
        at += 8
        if ln == 0 or at + ln > len(body):
            raise FormatError(f"commit {n}: frame {i} truncated")
        frame = body[at: at + ln]
        if zlib.crc32(frame) & 0xFFFFFFFF != crc:
            raise FormatError(f"commit {n}: frame {i} CRC mismatch")
        ops.append(decode_op(frame[0], frame[1:]))
        at += ln
    if at != len(body):
        raise FormatError(f"commit {n}: trailing bytes after {count} frames")
    if expect is not None and n != expect:
        raise FormatError(f"commit object claims {n} under the key of {expect}")
    return {"commit": n, "writer": writer, "nonce": nonce, "created_ms": created, "ops": ops}


# ---- a local plane ---------------------------------------------------------------------------------------------------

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
