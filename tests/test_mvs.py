"""The .mvs codec against the v2 spec, and against commit objects Mixpeek's shard wrote (tests/fixtures/mvs-shard/,
made by the shard's own v2::write::frame::encode; see tests/fixtures/mvs-shard/README.md)."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from minipeek import mvs

FIX = Path(__file__).parent / "fixtures" / "mvs-shard"
WRITER = bytes([7] * 16)


def _plain(op: tuple) -> dict:
    """An op in the shape the shard-side tool prints (commit-N.json)."""
    k = op[0]
    if k == "upsert":
        vecs = []
        for name, v in op[2].items():
            if isinstance(v, dict):
                vecs.append([name, {"sparse": {"indices": list(v["indices"]), "values": [float(x) for x in v["values"]]}}])
            elif np.asarray(v).ndim == 2:
                vecs.append([name, {"multi": [[float(x) for x in t] for t in v]}])
            else:
                vecs.append([name, {"dense": [float(x) for x in v]}])
        return {"op": "upsert", "id": op[1], "vectors": vecs, "payload": op[3]}
    if k == "patch":
        return {"op": "patch", "id": op[1], "set": op[2], "unset": op[3]}
    if k == "delete":
        return {"op": "delete", "id": op[1]}
    if k == "delete_by_filter":
        return {"op": "delete_by_filter", "filter": op[1]}
    return {"op": "delete_namespace"}


def _ops(plain: list[dict]) -> list[tuple]:
    out = []
    for o in plain:
        if o["op"] == "upsert":
            vecs = {}
            for name, v in o["vectors"]:
                (kind, val), = v.items()
                vecs[name] = {"indices": val["indices"], "values": val["values"]} if kind == "sparse" else val
            out.append(("upsert", o["id"], vecs, o["payload"]))
        elif o["op"] == "patch":
            out.append(("patch", o["id"], o["set"], o["unset"]))
        elif o["op"] == "delete":
            out.append(("delete", o["id"]))
        elif o["op"] == "delete_by_filter":
            out.append(("delete_by_filter", o["filter"]))
        else:
            out.append(("delete_namespace",))
    return out


def _f32(x):
    return [float(np.float32(v)) for v in x]


def _norm(o: dict) -> dict:
    """f32-rounded, for comparing vectors that went through f32 on one side."""
    if o["op"] != "upsert":
        return o
    vecs = []
    for name, v in o["vectors"]:
        (kind, val), = v.items()
        if kind == "dense":
            val = _f32(val)
        elif kind == "multi":
            val = [_f32(t) for t in val]
        else:
            val = {"indices": val["indices"], "values": _f32(val["values"])}
        vecs.append([name, {kind: val}])
    return {**o, "vectors": vecs}


def test_names_sort_newest_first():
    assert mvs.desc(1) == "18446744073709551614" and len(mvs.desc(0)) == 20
    names = sorted(mvs.desc(n) for n in (1, 2, 10, 300))
    assert [mvs.undesc(x) for x in names] == [300, 10, 2, 1]
    assert mvs.undesc("123") is None and mvs.undesc("x" * 20) is None and mvs.undesc("99999999999999999999") is None


def test_commit_layout_and_round_trip():
    ops = [("upsert", "d1", {"e": np.array([1, 2, 3], np.float32)}, {"b": 1, "a": "é"}), ("delete", "d0")]
    b = mvs.encode_commit(5, ops, WRITER, created_ms=42, nonce=9)
    assert b[:8] == b"MVS2WAL1" and b[-8:] == b"MVS2WAL1"
    magic, ver, flags, n, writer, nonce, created, count, blen = mvs.HEADER.unpack_from(b)
    assert (ver, flags, n, writer, nonce, created, count) == (1, 0, 5, WRITER, 9, 42, 2)
    assert 64 + blen + 16 == len(b)
    raw, _ = struct.unpack_from("<II", b, 64)
    assert raw & 0x80000000 and b[72] == 1  # CRC flag set; first frame is an Upsert
    c = mvs.decode_commit(b, expect=5)
    assert c["ops"][0][:2] == ("upsert", "d1") and c["ops"][0][2]["e"].tolist() == [1.0, 2.0, 3.0]
    assert mvs._json_bytes(c["ops"][0][3]) == b'{"a":"\xc3\xa9","b":1}'  # compact, UTF-8, keys sorted, as serde_json writes it
    assert b'{"a":"\xc3\xa9","b":1}' in b  # and that is what the frame holds
    assert c["ops"][1] == ("delete", "d0")


def test_large_bodies_are_zstd_and_flagged():
    ops = [("upsert", f"d{i}", {"e": np.arange(128, dtype=np.float32)}, {"i": i}) for i in range(200)]
    b = mvs.encode_commit(1, ops, WRITER)
    assert mvs.HEADER.unpack_from(b)[2] & mvs.ZSTD
    assert len(mvs.decode_commit(b)["ops"]) == 200
    small = mvs.encode_commit(1, ops[:1], WRITER)
    assert mvs.HEADER.unpack_from(small)[2] == 0


@pytest.mark.parametrize("damage, error", [
    (lambda b: b[:70], "commit object of"),
    (lambda b: b"X" + b[1:], "magic"),
    (lambda b: b[:8] + b"\x02\x00" + b[10:], "version"),
    (lambda b: b[:80] + bytes([b[80] ^ 1]) + b[81:], "digest"),
])
def test_damaged_commits_are_refused(damage, error):
    b = mvs.encode_commit(3, [("delete", "x"), ("delete", "y")], WRITER)
    with pytest.raises(mvs.MvsError, match=error):
        mvs.decode_commit(damage(b))
    with pytest.raises(mvs.MvsError, match="claims 3"):
        mvs.decode_commit(b, expect=4)


def test_a_gap_is_refused_and_numbers_are_claimed_once(tmp_path):
    p = mvs.Plane(tmp_path)
    p.create("ns_1")
    assert [p.commit("ns_1", [("delete", str(i))]) for i in range(3)] == [1, 2, 3]
    other = mvs.Plane(tmp_path)  # a second writer moves to the next free number
    assert other.commit("ns_1", [("delete", "z")]) == 4
    assert [c["commit"] for c in p.read("ns_1", after=1)] == [2, 3, 4]
    (tmp_path / "ns" / "ns_1" / "wal" / f"{mvs.desc(2)}.wal").unlink()
    with pytest.raises(mvs.FormatError, match="commit 2 is missing"):
        list(p.read("ns_1"))
    with pytest.raises(mvs.FormatError):
        p.prefix("bad/id")


def test_ops_fold_as_the_format_defines():
    rows = {}
    for op in [("upsert", "a", {"v": [1.0]}, {"n": 3, "t": ["x"], "c": {"d": 1}}),
               ("upsert", "a", {"w": [2.0]}, {"n": 3, "t": ["x"], "c": {"d": 1}}),
               ("patch", "a", {"n": 4}, ["c.d", "t"]),
               ("upsert", "b", {}, {"n": 3}),
               ("delete_by_filter", {"field": "n", "operator": "eq", "value": 3})]:
        mvs.apply(rows, op)
    assert set(rows) == {"a"} and rows["a"]["payload"] == {"n": 4, "c": {}} and set(rows["a"]["vectors"]) == {"v", "w"}


@pytest.mark.skipif(not FIX.is_dir(), reason="no shard fixtures")
def test_reads_what_mixpeeks_shard_wrote():
    files = sorted(FIX.glob("*.wal"))
    assert len(files) == 5
    for f in files:
        n = mvs.undesc(f.name)
        want = json.loads((FIX / f"commit-{n}.json").read_text())
        c = mvs.decode_commit(f.read_bytes(), expect=n)
        assert c["writer"] == WRITER and c["nonce"] == 0x0123_4567_89AB_CDEF + n and c["created_ms"] == 1_764_000_000_000 + n
        assert [_norm(_plain(op)) for op in c["ops"]] == [_norm(o) for o in want["ops"]], f.name


@pytest.mark.skipif(not FIX.is_dir(), reason="no shard fixtures")
def test_writes_the_same_bytes_as_mixpeeks_shard():
    """For a body stored raw, minipeek's encoder and the shard's agree byte for byte (zstd bytes depend on the zstd
    build, so the compressed fixture is compared by what it decodes to, above)."""
    same = 0
    for f in sorted(FIX.glob("*.wal")):
        n = mvs.undesc(f.name)
        shard = f.read_bytes()
        if mvs.HEADER.unpack_from(shard)[2] & mvs.ZSTD:
            continue
        ops = _ops(json.loads((FIX / f"commit-{n}.json").read_text())["ops"])
        mine = mvs.encode_commit(n, ops, WRITER, created_ms=1_764_000_000_000 + n, nonce=0x0123_4567_89AB_CDEF + n)
        assert mine == shard, f.name
        same += 1
    assert same == 4


def test_rows_for_one_collection_cannot_name_another(tmp_path):
    from minipeek.store import Conflict, Store

    s = Store(tmp_path)
    ns = s.create_namespace({"namespace_name": "x"})
    a, b = ns.put("collections", {"collection_name": "a"}), ns.put("collections", {"collection_name": "b"})
    ns.write_rows("collections", a["collection_id"], [{"document_id": "d1", "collection_id": a["collection_id"]}])
    with pytest.raises(Conflict):
        ns.write_rows("collections", b["collection_id"], [{"document_id": "d1", "collection_id": a["collection_id"]}])
    ns.write_rows("collections", b["collection_id"], [{"document_id": "d2"}])  # no collection_id: it is b's
    assert [d["collection_id"] for d in ns.rows("collections", b["collection_id"])] == [b["collection_id"]]
    assert [d["document_id"] for d in ns.rows("collections", a["collection_id"])] == ["d1"]
    ns.delete("collections", b["collection_id"])
    assert [d["document_id"] for d in ns.all_documents()] == ["d1"]
    ops = [op[0] for c in s.plane.read(ns.id) for op in c["ops"]]
    assert ops == ["upsert", "upsert", "delete"]


def test_the_codec_is_mvs_formats_own_copy():
    """minipeek/_mvs_wal.py is mvs-format's python/mvs/wal.py, byte for byte as recorded in _mvs_wal.UPSTREAM."""
    import hashlib
    from pathlib import Path

    d = Path(mvs.__file__).parent
    pin = dict(line.split(" ", 1) for line in (d / "_mvs_wal.UPSTREAM").read_text().splitlines()[1:] if " " in line)
    assert hashlib.sha256((d / "_mvs_wal.py").read_bytes()).hexdigest() == pin["sha256"]
    assert mvs.encode_commit.__module__.endswith("_mvs_wal")
