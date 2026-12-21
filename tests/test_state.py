"""minipeek's state is MVS: tables of JSON rows, one commit per write, read back by any process and imported from the
JSON files an older minipeek wrote."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from minipeek import cli, experiments, measure, mvs, revisions, state, trials
from minipeek.store import Store

ROOT = Path(__file__).resolve().parents[1]


def table(tmp_path, tid="t"):
    return state.Table(mvs.Plane(tmp_path / "state"), tid)


def test_one_put_is_one_commit_and_every_reader_sees_all_of_it(tmp_path):
    t = table(tmp_path)
    n = t.put({"a": {"x": 1}, "b": {"x": 2}, "c": {"x": 3}})
    assert n == 1 and t.head == 1
    wal = list((tmp_path / "state" / "ns" / "t" / "wal").glob("*.wal"))
    assert len(wal) == 1
    c = mvs.decode_commit(wal[0].read_bytes())
    assert [op[0] for op in c["ops"]] == ["upsert"] * 3
    other = table(tmp_path)
    assert other.rows() == {"a": {"x": 1}, "b": {"x": 2}, "c": {"x": 3}} and other.head == 1


def test_unchanged_rows_are_not_written_and_a_delete_is_a_row_gone(tmp_path):
    t = table(tmp_path)
    t.put({"a": {"x": 1}, "b": {"x": 2}})
    assert t.put({"a": {"x": 1}}) == 1  # nothing changed: no commit
    assert t.put({"a": {"x": 1}, "b": None, "c": {"x": 3}}) == 2
    assert t.put({"gone": None}) == 2  # deleting what is not there writes nothing
    again = table(tmp_path)
    assert again.rows() == {"a": {"x": 1}, "c": {"x": 3}} and again.get("b") is None and again.get("b", 7) == 7


def test_refresh_reads_another_processs_commit(tmp_path):
    t = table(tmp_path)
    t.put({"mine": {"v": 1}})
    assert t.refresh() is False  # nothing new: one stat
    code = (f"from minipeek import mvs, state; t = state.Table(mvs.Plane({str(tmp_path / 'state')!r}), 't'); "
            "t.put({'theirs': {'v': 2}, 'mine': {'v': 3}})")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT, env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"})
    assert t.refresh() is True
    assert t.rows() == {"mine": {"v": 3}, "theirs": {"v": 2}} and t.head == 2
    assert t.take_touched() == {"mine", "theirs"} and t.take_touched() == set()


def test_a_writer_that_loses_the_number_reads_the_other_commit_first(tmp_path):
    a, b = table(tmp_path), table(tmp_path)
    a.put({"n:1": {"n": 1}})
    b.refresh()
    seen = []

    def next_number(tb):
        n = 1 + max(r["n"] for r in tb.rows("n:").values())
        seen.append(n)
        if len(seen) == 1:  # another writer takes the next number between this read and this write
            a.put({f"n:{n}": {"n": n}})
        return {f"n:{n}": {"n": n}}
    b.update(next_number)
    assert seen == [2, 3] and sorted(r["n"] for r in table(tmp_path).rows().values()) == [1, 2, 3]


def test_a_row_carries_vectors_and_a_restart_reads_them_back(tmp_path):
    t = table(tmp_path)
    t.put({"w": {"model": "m"}}, vectors={"w": {"weights": [0.5, 0.25, 1.0]}})
    back = table(tmp_path)
    assert back.get("w") == {"model": "m"}
    assert np.allclose(back.vectors("w")["weights"], [0.5, 0.25, 1.0])


def test_rows_must_be_objects(tmp_path):
    with pytest.raises(TypeError):
        table(tmp_path).put({"a": [1, 2]})


def test_a_namespace_commits_only_what_changed_and_resources_with_batches(tmp_path):
    store = Store(tmp_path)
    ns = store.create_namespace({"namespace_name": "n"})
    ns.put("buckets", {"bucket_name": "b"})
    head = ns.table.head
    ns.put("buckets", {"bucket_name": "c"})
    c = mvs.decode_commit(next(f.read_bytes() for f in (tmp_path / "state" / "ns" / f"ns-{ns.id}" / "wal").glob("*.wal")
                               if mvs.undesc(f.name) == head + 1))
    assert [op[1] for op in c["ops"]] == [f"resource:buckets:{ns.get('buckets', 'c')['bucket_id']}"]  # b is not written again
    bid = ns.get("buckets", "b")["bucket_id"]
    ns.batches["btch_1"] = {"batch_id": "btch_1", "bucket_id": bid, "status": "DRAFT"}
    ns.get("buckets", "b")["note"] = "changed with its batch"
    ns.save()
    c = mvs.decode_commit(next(f.read_bytes() for f in (tmp_path / "state" / "ns" / f"ns-{ns.id}" / "wal").glob("*.wal")
                               if mvs.undesc(f.name) == ns.table.head))
    assert sorted(op[1] for op in c["ops"]) == ["batch:btch_1", f"resource:buckets:{bid}"]  # one commit, both rows
    # another process (here: another store object) reads all of it, and its delete reaches this one
    other = Store(tmp_path).namespace("n")
    assert other.batches["btch_1"]["status"] == "DRAFT" and other.get("buckets", "b")["note"] == "changed with its batch"
    other.delete("buckets", "c")
    assert [b["bucket_name"] for b in ns.list("buckets")] == ["b"]
    # the namespace record is a row of the store table; nothing is kept in namespace.json
    assert state.Table(mvs.Plane(tmp_path / "state"), "store").get(f"namespace:{ns.id}")["record"]["namespace_name"] == "n"
    assert not list(tmp_path.rglob("*.json")) or all(p.name == "exists.json" for p in tmp_path.rglob("*.json"))
    Store(tmp_path).delete_namespace("n")
    assert Store(tmp_path).find_namespace("n") is None and not (tmp_path / "state" / "ns" / f"ns-{ns.id}").exists()


KEY = {"dataset": "roles", "version": 1, "truth": "person",
       "objects": {"v1": {"length": 10, "spans": [{"start": 0, "end": 4, "label": "a"}, {"start": 4, "end": 10, "label": "b"}]}}}


def old_store(root: Path) -> dict:
    """A store as an older minipeek left it: JSON files everywhere."""
    w = lambda p, x: (p.parent.mkdir(parents=True, exist_ok=True), p.write_text(json.dumps(x)))  # noqa: E731
    d = root / "namespaces" / "old"
    rec = {"namespace_id": "ns_0123456789", "namespace_name": "old"}
    w(d / "namespace.json", rec)
    mvs.Plane(root / "mvs").create(rec["namespace_id"])  # its documents were MVS already
    w(d / "resources.json", {"buckets": {"bkt_1": {"bucket_id": "bkt_1", "bucket_name": "files"}},
                             "collections": {"col_1": {"collection_id": "col_1", "collection_name": "docs"}}})
    w(d / "batches.json", {"btch_1": {"batch_id": "btch_1", "bucket_id": "bkt_1", "status": "COMPLETED"}})
    w(d / "adapters.json", {"bkt_1": {"copied": ["a"], "runs": [[1.0, 1]], "last_flush_at": 1.0}})
    w(d / "taxonomy_analytics_runs.json", {"taxrun_1": {"run_id": "taxrun_1", "taxonomy_id": "tax_1"}})
    w(d / "uploads" / "up1" / "upload.json", {"upload_id": "up1", "filename": "a.mp4", "status": "UPLOADED"})
    (d / "uploads" / "up1" / "a.mp4").write_bytes(b"media")
    w(root / "trials" / "a_cuts" / "1.json", {"n": 1, "at": 1.0, "result": {"dataset": "a/cuts"}})
    w(root / "trials" / "a_cuts" / "2.json", {"n": 2, "at": 2.0, "result": {"dataset": "a/cuts"}})
    w(root / "revisions" / "old" / "1.json", {"namespace": "old", "revision": 1, "applied_at": "t", "body": {"v": 1}})
    w(root / "experiments" / "x-1.json", {"id": "x-1", "goal": "g", "status": "done"})
    w(root / "keys" / "k.json", KEY)
    w(root / "keys" / "k.json.trials.json", {"key_sha256": "abc", "frozen_at": "2026-01-01T00:00:00Z"})
    return rec


def test_an_old_store_is_imported_once_and_its_files_are_renamed(tmp_path):
    old_store(tmp_path)
    store = Store(tmp_path)
    ns = store.namespace("old")
    assert ns.id == "ns_0123456789" and [b["bucket_name"] for b in ns.list("buckets")] == ["files"]
    assert ns.get("collections", "docs")["collection_id"] == "col_1" and ns.batches["btch_1"]["status"] == "COMPLETED"
    assert ns.table.get("adapter:bkt_1")["copied"] == ["a"] and ns.table.get("taxonomy_run:taxrun_1")["taxonomy_id"] == "tax_1"
    assert ns.table.get("upload:up1")["filename"] == "a.mp4"
    assert (tmp_path / "namespaces" / "old" / "uploads" / "up1" / "a.mp4").read_bytes() == b"media"  # a blob stays a file
    assert [t["n"] for t in trials.load(tmp_path, "a/cuts")] == [1, 2]
    assert trials.record(tmp_path, {"dataset": "a/cuts"})["n"] == 3
    assert revisions.get(tmp_path, "old", 1) == {"v": 1} and revisions.latest(tmp_path, "old") == 1
    assert experiments.get(tmp_path, "x-1")["goal"] == "g"
    assert measure.times(tmp_path / "keys" / "k.json", tmp_path)["frozen_at"] == "2026-01-01T00:00:00Z"
    for f in ("namespaces/old/namespace.json", "namespaces/old/resources.json", "namespaces/old/batches.json",
              "namespaces/old/adapters.json", "namespaces/old/taxonomy_analytics_runs.json",
              "namespaces/old/uploads/up1/upload.json", "trials/a_cuts/1.json", "revisions/old/1.json",
              "experiments/x-1.json", "keys/k.json.trials.json"):
        assert not (tmp_path / f).exists() and (tmp_path / (f + ".imported")).exists(), f
    heads = {x["id"]: x["head"] for x in state.listing(tmp_path)}
    state._open.clear()
    state._migrated.clear()
    again = Store(tmp_path)  # a second open imports nothing more
    assert {x["id"]: x["head"] for x in state.listing(tmp_path)} == heads
    assert again.namespace("old").batches["btch_1"]["status"] == "COMPLETED"


def test_inspect_lists_tables_and_prints_rows(tmp_path, capsys):
    old_store(tmp_path)
    s = Store(tmp_path)
    s.namespace("old").table.put({"model:m": {"name": "m"}}, vectors={"model:m": {"w": [1.0, 2.0, 3.0]}})
    assert cli.main(["--home", str(tmp_path), "inspect", "--json"]) == 0
    listed = {x["id"]: x for x in json.loads(capsys.readouterr().out)}
    assert listed["store"]["kind"] == "state" and listed["store"]["rows"] == 1
    assert listed["trials"]["rows"] == 2 and listed["ns-ns_0123456789"]["rows"] == 7
    assert listed["ns_0123456789"] == {"kind": "data", "id": "ns_0123456789", "name": "old", "rows": 0, "head": 0}
    assert cli.main(["--home", str(tmp_path), "inspect"]) == 0
    text = capsys.readouterr().out
    assert "state  trials" in text and "data   old (ns_0123456789)" in text
    assert cli.main(["--home", str(tmp_path), "inspect", "ns-ns_0123456789"]) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    row = next(x for x in lines if x["id"] == "model:m")
    assert row["payload"] == {"name": "m"} and row["vectors"] == {"w": 3} and row["commit"] >= 1
    assert cli.main(["--home", str(tmp_path), "inspect", "ns-ns_0123456789", "--vectors"]) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert next(x for x in lines if x["id"] == "model:m")["vectors"] == {"w": [1.0, 2.0, 3.0]}
    assert cli.main(["--home", str(tmp_path), "inspect", "nothing"]) == 2
