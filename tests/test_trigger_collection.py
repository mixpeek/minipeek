"""POST /v1/collections/{id}/trigger, as on Mixpeek: a collection added after its parent finished holds nothing until
it is triggered; the trigger runs the parent's documents through it, then the collections it feeds, and a second
trigger skips what it already made."""
import time

from fastapi.testclient import TestClient

from minipeek.server import create_app
from minipeek.store import Store

H = {"X-Namespace": "app"}
PASS = {"feature_extractor_name": "passthrough_extractor", "version": "v1", "field_passthrough": [{"source_path": "text"}]}


def _wait(c, task):
    for _ in range(600):
        if c.get(f"/v1/tasks/{task}", headers=H).json().get("status") in ("COMPLETED", "COMPLETED_WITH_ERRORS", "FAILED"):
            return
        time.sleep(0.05)
    raise AssertionError("task did not finish")


def _count(c, col):
    return len(c.post(f"/v1/collections/{col}/documents/list", headers=H, json={}).json()["results"])


def test_a_collection_added_after_its_parent_finished_is_filled_by_a_trigger(tmp_path):
    c = TestClient(create_app(Store(tmp_path)))
    c.post("/v1/namespaces", json={"namespace_name": "app"})
    b = c.post("/v1/buckets", headers=H, json={"bucket_name": "notes",
                                                "bucket_schema": {"properties": {"text": {"type": "string"}}}}).json()
    parent = c.post("/v1/collections", headers=H, json={"collection_name": "notes_c", "source": {"type": "bucket",
                    "bucket_ids": [b["bucket_id"]]}, "feature_extractor": PASS}).json()
    objs = [c.post(f"/v1/buckets/{b['bucket_id']}/objects", headers=H, json={"text": t}).json()["object_id"]
            for t in ("first note", "second note", "third note")]
    bt = c.post(f"/v1/buckets/{b['bucket_id']}/batches", headers=H, json={"object_ids": objs}).json()
    _wait(c, c.post(f"/v1/buckets/{b['bucket_id']}/batches/{bt['batch_id']}/submit", headers=H, json={}).json()["task_id"])
    assert _count(c, parent["collection_id"]) == 3

    # added after the parent finished, with a child of its own: both empty
    child = c.post("/v1/collections", headers=H, json={"collection_name": "notes_child", "source": {"type": "collection",
                   "collection_ids": [parent["collection_id"]]}, "feature_extractor": PASS}).json()
    grand = c.post("/v1/collections", headers=H, json={"collection_name": "notes_grand", "source": {"type": "collection",
                   "collection_ids": [child["collection_id"]]}, "feature_extractor": PASS}).json()
    assert _count(c, child["collection_id"]) == 0

    r = c.post(f"/v1/collections/{child['collection_id']}/trigger", headers=H, json={})
    assert r.status_code == 202, r.text
    body = r.json()
    assert body["collection_id"] == child["collection_id"] and body["source_collection_ids"] == [parent["collection_id"]]
    assert body["document_count"] == 3 and body["task_id"] and body["batch_id"]
    _wait(c, body["task_id"])
    assert _count(c, child["collection_id"]) == 3 and _count(c, grand["collection_id"]) == 3
    assert _count(c, parent["collection_id"]) == 3  # the parent is not run again

    # again: skip leaves what is there
    _wait(c, c.post(f"/v1/collections/{child['collection_id']}/trigger", headers=H, json={}).json()["task_id"])
    assert _count(c, child["collection_id"]) == 3 and _count(c, grand["collection_id"]) == 3

    # a filter limits which parent documents run, by name too
    filt = c.post("/v1/collections", headers=H, json={"collection_name": "notes_f", "source": {"type": "collection",
                  "collection_ids": [parent["collection_id"]]}, "feature_extractor": PASS}).json()
    t = c.post("/v1/collections/notes_f/trigger", headers=H, json={"source_filters": {"AND": [
        {"field": "text", "operator": "eq", "value": "second note"}]}}).json()
    _wait(c, t["task_id"])
    assert _count(c, filt["collection_id"]) == 1
