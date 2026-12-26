"""A restart reads a namespace's checkpoint and the commits after it, not every commit.

A first full photo library (6,700 of 14,319 files, 2026-12-26) left about 35,000 commit files across the documents'
and the state's write logs. minipeek writes no generation, so each restart read all of them: /healthz answered after
about 100 s and the first list later still. Now replay keeps a checkpoint per namespace beside the plane, and a
restart reads it plus the commits written since.
"""
import numpy as np
import pytest

from minipeek import mvs, state
from minipeek.store import Store


@pytest.fixture(autouse=True)
def _every(monkeypatch):
    monkeypatch.setattr(mvs, "CHECKPOINT_EVERY", 10, raising=False)


def _count_reads(monkeypatch):
    seen = {"commits": 0}
    real = mvs.Plane.read

    def read(self, ns, after=0):
        for c in real(self, ns, after):
            seen["commits"] += 1
            yield c

    monkeypatch.setattr(mvs.Plane, "read", read)
    return seen


def test_a_restart_reads_the_checkpoint_and_only_the_commits_after_it(tmp_path, monkeypatch):
    plane = mvs.Plane(tmp_path / "state")
    t = state.Table(plane, "t")
    for i in range(30):
        t.put({f"r{i}": {"i": i}}, vectors={f"r{i}": {"w": [float(i), 1.0]}} if i % 3 == 0 else None)
    t.put({"r4": None})  # a delete
    t.put({"r1": {"i": 100}})  # rewritten: keeps its first-written place
    first = state.Table(plane, "t")
    assert len(first) == 29  # a full read, which writes the checkpoint
    assert list((tmp_path / "state" / ".checkpoints" / "t").glob("*.ckpt"))
    t.put({"late": {"i": -1}})

    seen = _count_reads(monkeypatch)
    back = state.Table(plane, "t")
    rows = back.rows()
    assert seen["commits"] == 1  # only the commit written after the checkpoint
    assert rows == t.rows() and list(rows) == list(t.rows())
    assert all(back.commit_of(i) == t.commit_of(i) for i in rows)
    assert np.allclose(back.vectors("r9")["w"], [9.0, 1.0])
    assert back.head == t.head


def test_the_store_restarts_from_the_checkpoint(tmp_path, monkeypatch):
    store = Store(tmp_path)
    ns = store.create_namespace({"namespace_name": "photos"})
    for i in range(25):
        ns.put("buckets", {"bucket_name": f"b{i}"})
    names = [b["bucket_name"] for b in Store(tmp_path).namespace("photos").list("buckets")]  # writes the checkpoint
    seen = _count_reads(monkeypatch)
    again = Store(tmp_path).namespace("photos")
    assert [b["bucket_name"] for b in again.list("buckets")] == names
    assert seen["commits"] < 5


def test_a_namespace_dropped_and_written_again_never_reads_an_old_checkpoint(tmp_path):
    plane = mvs.Plane(tmp_path / "state")
    t = state.Table(plane, "t")
    for i in range(15):
        t.put({f"r{i}": {"i": i}})
    assert len(state.Table(plane, "t")) == 15
    ck = next((tmp_path / "state" / ".checkpoints" / "t").glob("*.ckpt"))
    saved = ck.read_bytes()
    plane.drop("t")
    t = state.Table(plane, "t")
    for i in range(15):
        t.put({f"new{i}": {"i": i}})
    ck.parent.mkdir(parents=True, exist_ok=True)
    ck.write_bytes(saved)  # the old checkpoint names commit 15, which now holds other bytes
    assert sorted(state.Table(plane, "t").rows()) == sorted(f"new{i}" for i in range(15))


def test_a_damaged_checkpoint_costs_one_full_read(tmp_path):
    plane = mvs.Plane(tmp_path / "state")
    t = state.Table(plane, "t")
    for i in range(12):
        t.put({f"r{i}": {"i": i}})
    assert len(state.Table(plane, "t")) == 12
    ck = next((tmp_path / "state" / ".checkpoints" / "t").glob("*.ckpt"))
    ck.write_bytes(ck.read_bytes()[:-20] + b"\0" * 20)
    assert state.Table(plane, "t").rows() == t.rows()


def test_the_plane_stays_plain_mvs(tmp_path):
    plane = mvs.Plane(tmp_path / "state")
    t = state.Table(plane, "t")
    for i in range(12):
        t.put({f"r{i}": {"i": i}})
    state.Table(plane, "t").rows()
    assert plane.namespaces() == ["t"]
    assert sorted(p.name for p in (tmp_path / "state" / "ns" / "t").iterdir()) == ["exists.json", "wal"]
    assert len(list(plane.read("t"))) == 12  # every commit is still there for any other reader
