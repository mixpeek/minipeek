"""MVS v2 commit objects: encode and decode, byte for byte as spec/format-v2.md section A.3.3 defines them.

A commit object is `P/wal/<desc(n)>.wal`:

    header (64 bytes)  magic MVS2WAL1, version u16 = 1, flags u16, commit u64, writer [16], nonce u64,
                       created_ms u64, op count u32, stored body length u64 (all little-endian)
    stored body        the op frames, raw, or zstd when flag bit 0 is set
    footer (16 bytes)  xxh3-64 (seed 0) of everything before it, then the magic again

Each op frame is `u32 len|0x80000000, u32 crc32(kind + payload), u8 kind, msgpack payload`. Payloads are positional
msgpack, as the shard's rmp-serde writes them:

    1 Upsert          [id, [[vector name, {"Dense": f32 LE bytes} | {"Sparse": [[u32...], f32 bytes]} | {"Multi": [f32 bytes...]}]...], JSON bytes]
    2 Patch           [id, JSON object bytes, [path, ...]]
    3 Delete          [id]
    4 DeleteByFilter  [filter JSON bytes]
    5 DeleteNamespace (empty payload)

Every refusal raises MvsError with the spec's refusal code (DigestMismatch, UnknownTag, BlockMissing).
"""

from __future__ import annotations

import io
import json
import secrets
import struct
import time
import zlib
from typing import Any

import msgpack
import numpy as np
import xxhash

MAGIC = b"MVS2WAL1"
VERSION = 1
HEADER = struct.Struct("<8sHHQ16sQQIQ")
FOOTER = 16
CRC_FLAG = 0x8000_0000
ZSTD = 1
RAW_LIMIT = 65_536
U64 = (1 << 64) - 1
KINDS = {1: "upsert", 2: "patch", 3: "delete", 4: "delete_by_filter", 5: "delete_namespace"}
KIND_OF = {v: k for k, v in KINDS.items()}
MAX_OPS = (1 << 24) - 1


class MvsError(ValueError):
    """A refusal. `code` is the spec's: DigestMismatch, UnknownTag, BlockMissing, NotFound, Invalid."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


def desc(n: int) -> str:
    """A number's name: u64::MAX - n as 20 digits, so byte order lists newest first (A.2.4)."""
    return f"{U64 - n:020d}"


def undesc(name: str) -> int | None:
    stem = name[:-4] if name.endswith(".wal") else (name[:-5] if name.endswith(".json") else name)
    if len(stem) != 20 or not stem.isdigit() or int(stem) > U64:
        return None
    return U64 - int(stem)


def json_bytes(v: Any) -> bytes:
    """JSON as the shard's serde_json writes it: compact, UTF-8, object keys sorted."""
    return json.dumps(v, separators=(",", ":"), ensure_ascii=False, sort_keys=True,
                      default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)).encode()


def _f32(v: Any) -> bytes:
    return np.ascontiguousarray(v, dtype="<f4").tobytes()


def _f32_of(b: bytes) -> np.ndarray:
    if len(b) % 4:
        raise MvsError("DigestMismatch", "f32 bytes not a multiple of 4")
    return np.frombuffer(b, dtype="<f4")


def _wire_vec(v: Any) -> dict:
    if isinstance(v, dict) and "indices" in v:
        return {"Sparse": [[int(i) for i in v["indices"]], _f32(v["values"])]}
    a = np.asarray(v, dtype=np.float32)
    return {"Multi": [_f32(t) for t in a]} if a.ndim == 2 else {"Dense": _f32(a)}


def _vec(w: dict) -> Any:
    (tag, v), = w.items()
    if tag == "Dense":
        return _f32_of(v)
    if tag == "Sparse":
        return {"indices": np.asarray(v[0], dtype=np.uint32), "values": _f32_of(v[1])}
    if tag == "Multi":
        return np.stack([_f32_of(t) for t in v]) if v else np.zeros((0, 0), np.float32)
    raise MvsError("UnknownTag", f"vector kind {tag!r}")


def encode_op(op: tuple) -> tuple[int, bytes]:
    """("upsert", id, {name: vector}, payload) | ("patch", id, set, unset) | ("delete", id)
    | ("delete_by_filter", filter) | ("delete_namespace",)"""
    k = op[0]
    if k == "upsert":
        body = [str(op[1]), [[n, _wire_vec(v)] for n, v in (op[2] or {}).items() if v is not None],
                op[4] if len(op) > 4 else json_bytes(op[3])]
    elif k == "patch":
        body = [str(op[1]), json_bytes(op[2]), list(op[3])]
    elif k == "delete":
        body = [str(op[1])]
    elif k == "delete_by_filter":
        body = [json_bytes(op[1])]
    elif k == "delete_namespace":
        return 5, b""
    else:
        raise MvsError("Invalid", f"unknown op {k!r}")
    return KIND_OF[k], msgpack.packb(body, use_bin_type=True)


def decode_op(kind: int, payload: bytes) -> tuple:
    if kind not in KINDS:
        raise MvsError("UnknownTag", f"op kind {kind} is not one of 1 to 5")
    if kind == 5:
        if payload:
            raise MvsError("DigestMismatch", "a namespace delete carries no payload")
        return ("delete_namespace",)
    try:
        b = msgpack.unpackb(payload, raw=False)
        if kind == 1:
            pid, vecs, pay = b
            return ("upsert", pid, {name: _vec(w) for name, w in vecs}, json.loads(pay))
        if kind == 2:
            return ("patch", b[0], json.loads(b[1]), list(b[2]))
        if kind == 3:
            return ("delete", b[0])
        return ("delete_by_filter", json.loads(b[0]))
    except MvsError:
        raise
    except Exception as e:  # malformed msgpack or JSON inside a frame whose CRC passed
        raise MvsError("DigestMismatch", f"op kind {kind} payload does not decode: {type(e).__name__}") from None


def encode_commit(n: int, ops: list[tuple], writer: bytes | None = None, created_ms: int | None = None,
                  nonce: int | None = None) -> bytes:
    if n < 1:
        raise MvsError("Invalid", "commit numbers start at 1")
    if len(ops) > MAX_OPS:
        raise MvsError("Invalid", f"{len(ops)} ops in one commit; the limit is {MAX_OPS}")
    frames = bytearray()
    for op in ops:
        kind, payload = encode_op(op)
        frame = bytes([kind]) + payload
        frames += struct.pack("<II", len(frame) | CRC_FLAG, zlib.crc32(frame) & 0xFFFFFFFF) + frame
    stored, flags = bytes(frames), 0
    if len(stored) > RAW_LIMIT:
        import zstandard

        stored, flags = zstandard.ZstdCompressor(level=1).compress(stored), ZSTD
    head = HEADER.pack(MAGIC, VERSION, flags, n, writer or secrets.token_bytes(16),
                       secrets.randbits(64) if nonce is None else nonce,
                       int(time.time() * 1000) if created_ms is None else created_ms, len(ops), len(stored))
    body = head + stored
    return body + struct.pack("<Q", xxhash.xxh3_64_intdigest(body)) + MAGIC


def decode_commit(data: bytes, expect: int | None = None, frames: list | None = None) -> dict:
    """Every check of A.3.3.1, in its order. Returns {commit, writer, nonce, created_ms, ops}."""
    if len(data) < HEADER.size + FOOTER:
        raise MvsError("DigestMismatch", f"commit object of {len(data)} bytes")
    if data[:8] != MAGIC or data[-8:] != MAGIC:
        raise MvsError("DigestMismatch", "bad commit magic")
    _, version, flags, n, writer, nonce, created, count, blen = HEADER.unpack_from(data)
    if version != VERSION:
        raise MvsError("UnknownTag", f"commit object version {version}")
    end = len(data) - FOOTER
    if xxhash.xxh3_64_intdigest(data[:end]) != struct.unpack_from("<Q", data, end)[0]:
        raise MvsError("DigestMismatch", "commit object digest mismatch")
    if HEADER.size + blen != end:
        raise MvsError("DigestMismatch", "commit body length disagrees with the object")
    stored = data[HEADER.size:end]
    if flags & ZSTD:
        import zstandard

        body = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(stored), read_across_frames=True).read()
    else:
        body = stored
    ops, at = [], 0
    for i in range(count):
        if at + 8 > len(body):
            raise MvsError("DigestMismatch", f"commit {n}: frame {i} header truncated")
        raw, crc = struct.unpack_from("<II", body, at)
        if not raw & CRC_FLAG:
            raise MvsError("DigestMismatch", f"commit {n}: frame {i} has no CRC")
        ln = raw & ~CRC_FLAG
        at += 8
        if ln == 0 or at + ln > len(body):
            raise MvsError("DigestMismatch", f"commit {n}: frame {i} truncated")
        frame = body[at: at + ln]
        if zlib.crc32(frame) & 0xFFFFFFFF != crc:
            raise MvsError("DigestMismatch", f"commit {n}: frame {i} CRC mismatch")
        ops.append(decode_op(frame[0], frame[1:]))
        if frames is not None:
            frames.append(frame)
        at += ln
    if at != len(body):
        raise MvsError("DigestMismatch", f"commit {n}: trailing bytes after {count} frames")
    if expect is not None and n != expect:
        raise MvsError("DigestMismatch", f"commit object claims {n} under the key of {expect}")
    return {"commit": n, "writer": writer, "nonce": nonce, "created_ms": created, "ops": ops}


# ---- the running setsum (A.5.2): a digest of every op, independent of how they were grouped into commits ----------
PRIMES = (4294967291, 4294967279, 4294967231, 4294967197, 4294967189, 4294967161, 4294967143, 4294967111)


class Setsum:
    def __init__(self):
        self.lanes, self.ops = [0] * 8, 0

    def add_frame(self, frame: bytes) -> None:
        """frame = the kind byte and the msgpack payload, as stored."""
        import hashlib

        d = hashlib.sha256(frame).digest()
        for i, p in enumerate(PRIMES):
            self.lanes[i] = (self.lanes[i] + int.from_bytes(d[4 * i: 4 * i + 4], "little") % p) % p
        self.ops += 1

    def hex(self) -> str:
        return b"".join(x.to_bytes(4, "little") for x in self.lanes).hex()
