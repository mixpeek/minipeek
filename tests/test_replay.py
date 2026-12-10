"""Record calls on one host and replay them on another (scripts/replay.py): here two minipeek stores, where every
namespace, bucket, collection, object and document id differs, so the replay has to learn and rewrite ids to find
every answer equal. A changed answer on the second host is counted and located."""
import importlib.util
import json
from pathlib import Path

from fastapi.testclient import TestClient

from minipeek.server import create_app
from minipeek.store import Store

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("replay", ROOT / "scripts" / "replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


def _session(c):
    c.post("/v1/namespaces", json={"namespace_name": "app"})
    H = {"X-Namespace": "app"}
    b = c.post("/v1/buckets", headers=H, json={"bucket_name": "notes", "bucket_schema": {"properties": {"text": {"type": "string"}}}}).json()
    col = c.post("/v1/collections", headers=H, json={"collection_name": "notes_c", "source": {"type": "bucket", "bucket_ids": [b["bucket_id"]]},
                                                     "feature_extractor": {"feature_extractor_name": "passthrough_extractor", "version": "v1",
                                                                           "field_passthrough": [{"source_path": "text"}]}}).json()
    o = c.post(f"/v1/buckets/{b['bucket_id']}/objects", headers=H, json={"text": "first note"}).json()
    bt = c.post(f"/v1/buckets/{b['bucket_id']}/batches", headers=H, json={"object_ids": [o["object_id"]]}).json()
    c.post(f"/v1/buckets/{b['bucket_id']}/batches/{bt['batch_id']}/submit", headers=H, json={})
    docs = c.post(f"/v1/collections/{col['collection_id']}/documents/list", headers=H, json={}).json()
    d = docs["results"][0]["document_id"]
    c.get(f"/v1/collections/{col['collection_id']}/documents/{d}", headers=H)
    c.post(f"/v1/collections/{col['collection_id']}/documents/distinct", headers=H, json={"field": "text"})
    c.get(f"/v1/objects/{o['object_id']}/decomposition-tree", headers=H)


def test_a_recording_replays_equal_on_another_store(tmp_path, monkeypatch):
    rec = tmp_path / "calls.jsonl"
    monkeypatch.setenv("MINIPEEK_RECORD_CALLS", str(rec))
    _session(TestClient(create_app(Store(tmp_path / "a"))))
    monkeypatch.delenv("MINIPEEK_RECORD_CALLS")
    calls = [json.loads(x) for x in rec.read_text().splitlines()]
    assert len(calls) >= 9 and all("authorization" not in json.dumps(c).lower() for c in calls)
    hosts = {"now": TestClient(create_app(Store(tmp_path / "b")))}

    def send(method, path, query, ns, body):
        r = hosts["now"].request(method, path + (f"?{query}" if query else ""), json=body, headers={"X-Namespace": ns} if ns else {})
        return r.status_code, (r.json() if r.content else None)
    res = replay.replay(calls, send)
    assert res["calls"] == len(calls) and res["equal"] == res["calls"], res["mismatches"]
    calls[-2]["response"]["values"][0]["count"] = 7  # a changed answer is counted and located
    hosts["now"] = TestClient(create_app(Store(tmp_path / "c")))
    res = replay.replay(calls, send)
    assert res["equal"] == res["calls"] - 1 and "count" in res["mismatches"][0]["diff"]
