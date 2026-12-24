"""Record calls on one host and replay them on another (scripts/replay.py): here two minipeek stores, where every
namespace, bucket, collection, object and document id differs, so the replay has to learn and rewrite ids to find
every answer equal. A changed answer on the second host is counted and located."""
import importlib.util
import json
import time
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
    task = c.post(f"/v1/buckets/{b['bucket_id']}/batches/{bt['batch_id']}/submit", headers=H, json={}).json()["task_id"]
    # the submit answers at once and the batch runs behind it, as on Mixpeek: a client waits for the task before it
    # reads the documents (reading at once raced the batch's thread and found none, 2 runs in about 10)
    for _ in range(600):
        if c.get(f"/v1/tasks/{task}", headers=H).json().get("status") in ("COMPLETED", "COMPLETED_WITH_ERRORS", "FAILED"):
            break
        time.sleep(0.05)
    docs = c.post(f"/v1/collections/{col['collection_id']}/documents/list", headers=H, json={}).json()
    d = docs["results"][0]["document_id"]
    c.get(f"/v1/collections/{col['collection_id']}/documents/{d}", headers=H)
    c.post(f"/v1/collections/{col['collection_id']}/documents/distinct", headers=H, json={"field": "text"})
    c.get(f"/v1/objects/{o['object_id']}/decomposition-tree", headers=H)


def test_a_recording_replays_equal_on_another_store(tmp_path, monkeypatch):
    from minipeek.service import Service

    slow = Service.submit_batch

    def late(self, *a, **k):  # the batch's thread starts late, as on a loaded machine: a reader that does not wait
        time.sleep(0.3)        # for the task finds no documents, every time
        return slow(self, *a, **k)
    monkeypatch.setattr(Service, "submit_batch", late)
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
    res = replay.replay(calls, send, sleep=lambda s: time.sleep(min(s, 0.05)))
    assert res["calls"] == len(replay.collapse_polls(calls)) and res["equal"] == res["calls"], res["mismatches"]
    calls[-2]["response"]["values"][0]["count"] = 7  # a changed answer is counted and located
    hosts["now"] = TestClient(create_app(Store(tmp_path / "c")))
    res = replay.replay(calls, send, sleep=lambda s: time.sleep(min(s, 0.05)))
    assert res["equal"] == res["calls"] - 1 and "count" in res["mismatches"][0]["diff"]


def test_the_ad_review_session_calls_the_41_routes_and_replays_equal(tmp_path, monkeypatch):
    """scripts/ad_review_session.py: the adapter's 41 routes on minipeek, a manifest sent as multipart with its
    parameters, a presigned upload, polls; replayed onto a second store, every answer is equal."""
    import re
    import shutil

    import pytest

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg makes the session's video")
    spec2 = importlib.util.spec_from_file_location("ad_review_session", ROOT / "scripts" / "ad_review_session.py")
    ss = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(ss)
    assert len(ss.ROUTES) == 41
    rec = tmp_path / "calls.jsonl"
    monkeypatch.setenv("MINIPEEK_RECORD_CALLS", str(rec))
    # the session triggers a sync and reads it in the next call; inline, the run has ended in both the recording and
    # the replay (a thread's finish raced that read and made this test fail one run in five on one Python)
    monkeypatch.setenv("MINIPEEK_SYNC_INLINE", "1")
    video = ss.make_video(tmp_path / "ad.mp4")
    s = ss.Session(ss.local_sender(tmp_path / "a"), "mp-replay-a")
    ss.run(s, (ROOT / "examples" / "ads.manifest.yaml").read_text(), video)
    monkeypatch.delenv("MINIPEEK_RECORD_CALLS")
    assert ss.missing(s.called) == []
    calls = [json.loads(x) for x in rec.read_text().splitlines()]
    assert any(c.get("form") and "manifest_file" in c["form"] for c in calls)
    c2 = TestClient(create_app(Store(tmp_path / "b")))

    def send(method, path, query, ns, body, form=None, raw=None, content_type=None):
        h = {"X-Namespace": ns} if ns else {}
        url = re.sub(r"^https?://[^/]+", "", path) + (f"?{query}" if query else "")
        if raw is not None:
            r = c2.request(method, url, content=raw, headers={**h, "Content-Type": content_type or "application/octet-stream"})
        elif form:
            r = c2.request(method, url, headers=h, files={
                k: (v.get("filename"), v["text"], v.get("content_type")) if v.get("filename") else (None, v["text"])
                for k, v in form.items()})
        else:
            r = c2.request(method, url, json=body, headers=h)
        return r.status_code, (r.json() if r.content else None)
    res = replay.replay(calls, send, {"mp-replay-a": "mp-replay-b"}, upload=video.read_bytes(), sleep=lambda _: None)
    assert res["skipped_uploads"] == 0 and res["equal"] == res["calls"], res["mismatches"]
    assert [u["status"] for u in res["uploads"]] == [200]


def test_ids_pair_by_name_when_hosts_list_in_another_order():
    """A host lists collections in its own order and may hold more (Cloud adds a taxonomy's labels collection), so
    ids are learned by name, never by position."""
    ids = {}
    rec = {"results": [{"collection_name": "a", "collection_id": "col_a1a1a1"}, {"collection_name": "b", "collection_id": "col_b1b1b1"}]}
    got = {"results": [{"collection_name": "labels", "collection_id": "col_9f9f9f"},
                       {"collection_name": "b", "collection_id": "col_b2b2b2"}, {"collection_name": "a", "collection_id": "col_a2a2a2"}]}
    replay.learn(rec, got, ids)
    assert ids == {"col_a1a1a1": "col_a2a2a2", "col_b1b1b1": "col_b2b2b2"}


def test_key_blocked_calls_are_listed_not_sent_or_counted():
    calls = [{"method": "POST", "path": "/v1/organizations/connections", "body": {}, "status": 200, "response": {}},
             {"method": "GET", "path": "/v1/events", "body": None, "status": 200, "response": {"results": []}}]
    sent = []

    def send(method, path, query, ns, body, **kw):
        sent.append(path)
        return 200, {"results": []}
    res = replay.replay(calls, send, key_blocked=["^/v1/organizations/connections"])
    assert sent == ["/v1/events"] and res["calls"] == 1 and res["equal"] == 1
    assert res["key_blocked"] == [{"call": 0, "method": "POST", "path": "/v1/organizations/connections"}]


def test_a_name_under_an_id_key_is_compared_never_mapped():
    """feature_extractor_id holds a name (multimodal_extractor_v1), not a minted id: two hosts that differ there differ."""
    ids = {}
    replay.learn({"feature_extractor_id": "multimodal_extractor_v1", "document_id": "doc_abc123def0"},
                 {"feature_extractor_id": "text_extractor_v1", "document_id": "doc_3f0ce9ce3d995372"}, ids)
    assert ids == {"doc_abc123def0": "doc_3f0ce9ce3d995372"}


def test_stand_in_model_set_aside_and_counted_everything_else_compared():
    """CI records with the hash embedder; Mixpeek ran the real model. Only the values naming the model (and a vector
    index's dimensions beside them) are set aside, and only where the recording names the stand-in."""
    import copy
    rec = {"_internal": {"provenance": {"model": "hash"}}, "duration": 4.0, "analysis_fps": None,
           "vector_indexes": [{"index": {"inference_name": "hash", "inference_service_id": "hash", "dimensions": 256}}]}
    cloud = {"_internal": {"provenance": {"model": "google__vertex_multimodal"}}, "duration": 4.017, "analysis_fps": 1.0,
             "vector_indexes": [{"index": {"inference_name": "intfloat__multilingual_e5_large_instruct",
                                           "inference_service_id": "intfloat/multilingual-e5-large-instruct",
                                           "dimensions": 1024}}]}
    w, g = copy.deepcopy(rec), copy.deepcopy(cloud)
    assert replay.stand_in(w, g) == 4
    diffs = replay.all_diffs(w, g)
    assert any("duration" in d for d in diffs) and any("analysis_fps" in d for d in diffs)
    assert not any("model" in d or "inference" in d or "dimensions" in d for d in diffs)
    # a real model on both sides is still compared, and so is one side naming the stand-in where the other has none
    w, g = {"model": "e5"}, {"model": "bge"}
    assert replay.stand_in(w, g) == 0 and replay.first_diff(w, g)
    w, g = {"model": "hash"}, {}
    assert replay.stand_in(w, g) == 0 and replay.first_diff(w, g)
